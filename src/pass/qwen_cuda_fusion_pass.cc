// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "pass/qwen_cuda_fusion_pass.h"

#include <algorithm>
#include <cctype>
#include <unordered_set>
#include "core/static_graph.h"
#include "src/operator/qwen_fused_ops.h"

namespace feather {
namespace {
const StaticNode* Producer(const StaticGraph& g, const std::string& value, const std::string& type) {
    auto* node = g.GetNode(g.GetProducer(value));
    return node && !node->removed && node->op_type == type ? node : nullptr;
}
bool Arity(const StaticNode* n, size_t inputs, size_t outputs = 1) {
    return n && n->inputs.size() == inputs && n->outputs.size() == outputs;
}
const model::NodeDesc* Description(const StaticGraph& g, const StaticNode& node) {
    for (const auto& n : g.model().graph.nodes) if (n.name == node.name) return &n;
    return nullptr;
}
template <typename T>
bool Attribute(const StaticGraph& g, const StaticNode& node, const std::string& key, const T& expected) {
    const auto* desc = Description(g,node);
    if (!desc) return false;
    auto it = desc->attributes.find(key);
    if (it == desc->attributes.end()) return false;
    const auto* value = std::get_if<T>(&it->second);
    return value && *value == expected;
}
bool Shape(const StaticGraph& g, const std::string& name, const std::vector<int64_t>& dims, DataType dtype) {
    const auto tensor = g.GetTensor(name);
    return tensor && tensor->dims().data() == dims && tensor->data_type() == dtype;
}
struct Pattern {
    model::NodeDesc replacement;
    std::vector<std::string> absorbed;
    std::string merged_node;
};
bool Safe(const StaticGraph& g, const Pattern& p) {
    std::unordered_set<std::string> names(p.absorbed.begin(),p.absorbed.end());
    for (const auto& input : p.replacement.inputs)
        if (names.count(g.GetProducer(input))) return false;
    names.insert(p.replacement.name);
    if (!p.merged_node.empty()) names.insert(p.merged_node);
    for (const auto& name : p.absorbed) {
        const auto* node = g.GetNode(name);
        if (!node || node->removed) return false;
        for (const auto& out : node->outputs) {
            if (g.IsGraphOutputValue(out)) return false;
            for (const auto& user : g.GetUsers(out)) if (!names.count(user)) return false;
        }
    }
    return true;
}
bool MatchDecay(const StaticGraph& g, const StaticNode& terminal, Pattern* p) {
    if (terminal.op_type != "Exp" || !Arity(&terminal,1)) return false;
    const auto* product = Producer(g,terminal.inputs[0],"Mul");
    if (!Arity(product,2)) return false;
    for (size_t m = 0; m < 2; ++m) {
        const auto* softplus = Producer(g,product->inputs[m],"Softplus");
        const auto* negative = Producer(g,product->inputs[1-m],"Neg");
        if (!Arity(softplus,1) || !Arity(negative,1)) continue;
        const auto* aexp = Producer(g,negative->inputs[0],"Exp");
        const auto* sum = Producer(g,softplus->inputs[0],"Add");
        if (!Arity(aexp,1) || !Arity(sum,2)) continue;
        for (size_t a = 0; a < 2; ++a) {
            const auto* input = Producer(g,sum->inputs[a],"Cast");
            const auto* dt = Producer(g,sum->inputs[1-a],"Cast");
            if (!Arity(input,1) || !Arity(dt,1) || !Attribute(g,*input,"to",int64_t{1}) ||
                !Attribute(g,*dt,"to",int64_t{1})) continue;
            operators::QwenDecayParam param{g.GetTensor(input->inputs[0]),g.GetTensor(dt->inputs[0]),
                                            g.GetTensor(aexp->inputs[0]),g.GetTensor(terminal.outputs[0])};
            if (!operators::ValidateQwenFused(param)) continue;
            bool valid = true;
            for (const auto& name : {input->outputs[0],sum->outputs[0],softplus->outputs[0],product->outputs[0]}) {
                const auto t = g.GetTensor(name);
                valid &= Shape(g,name,param.input->dims().data(),DataType::FP32) && t && !t->quantization().enabled;
            }
            for (const auto& name : {dt->outputs[0],aexp->outputs[0],negative->outputs[0]}) {
                const auto t = g.GetTensor(name);
                valid &= Shape(g,name,param.dt_bias->dims().data(),DataType::FP32) && t && !t->quantization().enabled;
            }
            if (!valid) continue;
            p->replacement = {terminal.name,"QwenDecay",{},
                {input->inputs[0],dt->inputs[0],aexp->inputs[0]},terminal.outputs,{}};
            p->absorbed = {input->name,dt->name,sum->name,softplus->name,aexp->name,negative->name,product->name};
            if (Safe(g,*p)) return true;
        }
    }
    return false;
}
bool MatchGatedNorm(const StaticGraph& g, const StaticNode& terminal, Pattern* p) {
    if (terminal.op_type != "Cast" || !Arity(&terminal,1) ||
        !Attribute(g,terminal,"to",int64_t{16})) return false;
    const auto* flat = Producer(g,terminal.inputs[0],"Reshape");
    if (flat && (flat->inputs.empty() || flat->inputs.size() > 2 || flat->outputs.size() != 1)) return false;
    const auto* product = Producer(g,flat ? flat->inputs[0] : terminal.inputs[0],"Mul");
    if (!Arity(product,2)) return false;
    for (size_t i = 0; i < 2; ++i) {
        const auto* norm = Producer(g,product->inputs[i],"QwenRmsNorm");
        const auto* silu = Producer(g,product->inputs[1-i],"SiLU");
        if (!Arity(norm,3) || !Arity(silu,1)) continue;
        const auto* desc = Description(g,*norm);
        if (!desc) continue;
        const auto offset = desc->attributes.find("weight_offset");
        if (offset != desc->attributes.end() && !Attribute(g,*norm,"weight_offset",0.f)) continue;
        const auto* gate_cast = Producer(g,silu->inputs[0],"Cast");
        if (!Arity(gate_cast,1) || !Attribute(g,*gate_cast,"to",int64_t{1})) continue;
        operators::QwenGatedRmsNormParam param{g.GetTensor(norm->inputs[0]),g.GetTensor(norm->inputs[1]),
            g.GetTensor(norm->inputs[2]),g.GetTensor(gate_cast->inputs[0]),g.GetTensor(terminal.outputs[0])};
        if (!operators::ValidateQwenFused(param) || param.input->data_type() != DataType::BF16) continue;
        const auto shape = param.input->dims().data();
        bool valid = true;
        for (const auto& name : {norm->outputs[0],gate_cast->outputs[0],silu->outputs[0],product->outputs[0]}) {
            const auto tensor = g.GetTensor(name);
            valid &= Shape(g,name,shape,DataType::FP32) && tensor && !tensor->quantization().enabled;
        }
        if (flat) {
            const auto t = g.GetTensor(flat->outputs[0]);
            valid &= t && Shape(g,flat->outputs[0],param.out->dims().data(),DataType::FP32) && !t->quantization().enabled;
        } else valid &= param.out->dims() == param.input->dims();
        if (!valid) continue;
        p->replacement = {terminal.name,"QwenGatedRmsNorm",{},
            {norm->inputs[0],norm->inputs[1],norm->inputs[2],gate_cast->inputs[0]},terminal.outputs,{}};
        p->absorbed = {norm->name,gate_cast->name,silu->name,product->name};
        if (flat) p->absorbed.push_back(flat->name);
        if (!Safe(g,*p)) continue;
        // Preserve the recurrent-to-BF16 boundary inside the new kernel. An
        // exposed/shared cast output keeps its own node and uses BF16 input.
        const auto* core_cast = Producer(g,norm->inputs[0],"Cast");
        if (Arity(core_cast,1) && Attribute(g,*core_cast,"to",int64_t{16}) &&
            Shape(g,core_cast->inputs[0],shape,DataType::FP32)) {
            auto extended = *p;
            extended.replacement.inputs[0] = core_cast->inputs[0];
            extended.absorbed.push_back(core_cast->name);
            param.input = g.GetTensor(core_cast->inputs[0]);
            if (operators::ValidateQwenFused(param) && Safe(g,extended)) *p = std::move(extended);
        }
        return true;
    }
    return false;
}
bool MatchCausalConv(const StaticGraph& g, const StaticNode& terminal, Pattern* p) {
    if (terminal.op_type != "Transpose" || !Arity(&terminal,1) ||
        !Attribute(g,terminal,"perm",std::vector<int64_t>{0,2,1})) return false;
    const auto* silu = Producer(g,terminal.inputs[0],"SiLU");
    if (!Arity(silu,1)) return false;
    const auto* flat = Producer(g,silu->inputs[0],"Reshape");
    if (!flat || flat->inputs.empty() || flat->inputs.size() > 2 || flat->outputs.size() != 1) return false;
    const auto* conv = g.GetNode(g.GetProducer(flat->inputs[0]));
    if (!Arity(conv,2) || (conv->op_type != "Conv" && conv->op_type != "Conv2D")) return false;
    const auto* input4 = Producer(g,conv->inputs[0],"Reshape");
    if (!input4 || input4->inputs.empty() || input4->inputs.size() > 2 || input4->outputs.size() != 1) return false;
    const auto* join = Producer(g,input4->inputs[0],"Concat");
    if (!Arity(join,2) || !Attribute(g,*join,"axis",int64_t{2})) return false;
    const auto* channels = Producer(g,join->inputs[1],"Transpose");
    if (!Arity(channels,1) || !Attribute(g,*channels,"perm",std::vector<int64_t>{0,2,1})) return false;
    const auto x = g.GetTensor(channels->inputs[0]);
    if (!x || x->dims().size() != 3) return false;
    const int64_t t = x->dims()[1], c = x->dims()[2];
    const StaticNode* slice = nullptr;
    for (const auto& name : g.GetUsers(join->outputs[0])) {
        const auto* n = g.GetNode(name);
        if (name == input4->name) continue;
        if (slice || !Arity(n,1) || n->op_type != "Slice" ||
            !Attribute(g,*n,"axis",int64_t{2}) || !Attribute(g,*n,"start",t) ||
            !Attribute(g,*n,"end",t+3)) return false;
        slice = n;
    }
    if (!slice) return false;
    operators::QwenCausalConvParam param{g.GetTensor(join->inputs[0]),x,g.GetTensor(conv->inputs[1]),
                                        g.GetTensor(terminal.outputs[0]),g.GetTensor(slice->outputs[0])};
    if (!operators::ValidateQwenFused(param) || !Attribute(g,*conv,"group",c)) return false;
    const auto* desc = Description(g,*conv);
    if (!desc) return false;
    // Accept only the exact causal depthwise convolution contract. Explicit
    // nondefault scalar attributes must not hide behind ONNX vector defaults.
    for (const auto& [key,value] : desc->attributes) {
        if (key == "group") continue;
        if (key == "strides" || key == "dilations") {
            if (!Attribute(g,*conv,key,std::vector<int64_t>{1,1})) return false;
        } else if (key == "pads") {
            if (!Attribute(g,*conv,key,std::vector<int64_t>{0,0,0,0})) return false;
        } else if (key == "stride_h" || key == "stride_w" || key == "dilation_h" || key == "dilation_w") {
            if (!Attribute(g,*conv,key,int64_t{1})) return false;
        } else if (key == "pad_h" || key == "pad_w") {
            if (!Attribute(g,*conv,key,int64_t{0})) return false;
        } else return false;
    }
    if (!Shape(g,channels->outputs[0],{1,c,t},DataType::BF16) ||
        !Shape(g,join->outputs[0],{1,c,t+3},DataType::BF16) ||
        !Shape(g,input4->outputs[0],{1,c,1,t+3},DataType::BF16) ||
        !Shape(g,conv->outputs[0],{1,c,1,t},DataType::BF16) ||
        !Shape(g,flat->outputs[0],{1,c,t},DataType::BF16) ||
        !Shape(g,silu->outputs[0],{1,c,t},DataType::BF16)) return false;
    for (const auto& name : {input4->outputs[0],conv->outputs[0]}) {
        const auto tensor = g.GetTensor(name);
        if (NormalizeDataLayout(tensor->layout()) == DataLayout::NHWC) return false;
    }
    p->replacement = {terminal.name,"QwenCausalConvSilu",{},
        {join->inputs[0],channels->inputs[0],conv->inputs[1]}, {terminal.outputs[0],slice->outputs[0]}, {}};
    p->absorbed = {channels->name,join->name,input4->name,conv->name,flat->name,silu->name};
    p->merged_node = slice->name;
    return Safe(g,*p);
}
bool MatchL2(const StaticGraph& g, const StaticNode& terminal, Pattern* p) {
    if (terminal.op_type != "Div" || !Arity(&terminal,2)) return false;
    const auto* root = Producer(g,terminal.inputs[1],"Sqrt");
    if (!Arity(root,1)) return false;
    const auto* add = Producer(g,root->inputs[0],"Add");
    if (!Arity(add,2)) return false;
    const StaticNode* sum = nullptr;
    std::string epsilon;
    for (size_t i = 0; i < 2; ++i) {
        sum = Producer(g,add->inputs[i],"ReduceSum");
        if (sum) { epsilon = add->inputs[1-i]; break; }
    }
    if (!Arity(sum,1) || !Attribute(g,*sum,"axes",std::vector<int64_t>{-1}) ||
        !Attribute(g,*sum,"keepdims",int64_t{1})) return false;
    const auto* square = Producer(g,sum->inputs[0],"Mul");
    if (!Arity(square,2) || square->inputs[0] != terminal.inputs[0] || square->inputs[1] != terminal.inputs[0]) return false;
    std::string input = terminal.inputs[0];
    const auto* cast = Producer(g,input,"Cast");
    if (cast && (!Arity(cast,1) || !Attribute(g,*cast,"to",int64_t{1}))) return false;
    if (cast) input = cast->inputs[0];
    operators::QwenL2NormParam param{g.GetTensor(input),g.GetTensor(epsilon),g.GetTensor(terminal.outputs[0])};
    if (!operators::ValidateQwenFused(param)) return false;
    auto reduced = param.input->dims().data(); reduced.back() = 1;
    const auto full = param.input->dims().data();
    for (const auto& value : {terminal.inputs[0],square->outputs[0]})
        if (!Shape(g,value,full,DataType::FP32)) return false;
    for (const auto& value : {sum->outputs[0],add->outputs[0],root->outputs[0]})
        if (!Shape(g,value,reduced,DataType::FP32)) return false;
    p->replacement = {terminal.name,"QwenL2Norm",{}, {input,epsilon},terminal.outputs,{}};
    p->absorbed = {root->name,add->name,sum->name,square->name};
    if (cast) p->absorbed.push_back(cast->name);
    return Safe(g,*p);
}
bool MatchUnaryMul(const StaticGraph& g, const StaticNode& terminal, Pattern* p) {
    if (terminal.op_type != "Mul" || !Arity(&terminal,2)) return false;
    for (size_t i = 0; i < 2; ++i) {
        const auto* activation = g.GetNode(g.GetProducer(terminal.inputs[i]));
        if (!Arity(activation,1) || (activation->op_type != "SiLU" && activation->op_type != "Sigmoid" &&
                                    activation->op_type != "Softplus")) continue;
        const int64_t kind = activation->op_type == "SiLU" ? 0 : activation->op_type == "Sigmoid" ? 1 : 2;
        operators::QwenUnaryMulParam param{g.GetTensor(activation->inputs[0]),g.GetTensor(terminal.inputs[1-i]),
                                           g.GetTensor(terminal.outputs[0]),kind};
        const auto intermediate = g.GetTensor(activation->outputs[0]);
        if (!operators::ValidateQwenFused(param) || !intermediate || intermediate->dims() != param.input->dims() ||
            intermediate->data_type() != param.input->data_type()) continue;
        p->replacement = {terminal.name,"QwenUnaryMul",{}, {activation->inputs[0],terminal.inputs[1-i]},terminal.outputs,{}};
        p->replacement.attributes["activation"] = kind;
        p->absorbed = {activation->name};
        if (Safe(g,*p)) return true;
    }
    return false;
}
bool MatchRotary(const StaticGraph& g, const StaticNode& terminal, Pattern* p) {
    const StaticNode* sum = &terminal;
    const bool partial = terminal.op_type == "Concat";
    if (partial) {
        if (!Arity(&terminal,2) || !Attribute(g,terminal,"axis",int64_t{3})) return false;
        sum = Producer(g,terminal.inputs[0],"Add");
    }
    if (!sum || sum->op_type != "Add" || !Arity(sum,2)) return false;
    const auto* a = Producer(g,sum->inputs[0],"Mul");
    const auto* b = Producer(g,sum->inputs[1],"Mul");
    if (!Arity(a,2) || !Arity(b,2)) return false;
    const auto* rotate = Producer(g,b->inputs[0],"Concat");
    if (!Arity(rotate,2) || !Attribute(g,*rotate,"axis",int64_t{3})) return false;
    const auto* neg = Producer(g,rotate->inputs[0],"Neg");
    if (!Arity(neg,1)) return false;
    const auto* halves = Producer(g,neg->inputs[0],"Split");
    if (!Arity(halves,1,2) || halves->outputs[0] != rotate->inputs[1] || halves->outputs[1] != neg->inputs[0] ||
        halves->inputs[0] != a->inputs[0] || !Attribute(g,*halves,"axis",int64_t{3})) return false;
    std::string input = halves->inputs[0];
    const StaticNode* split = nullptr;
    if (partial) {
        split = Producer(g,input,"Split");
        if (!Arity(split,1,2) || split->outputs[0] != input || split->outputs[1] != terminal.inputs[1] ||
            !Attribute(g,*split,"axis",int64_t{3})) return false;
        input = split->inputs[0];
    }
    const auto rot_tensor = g.GetTensor(halves->inputs[0]);
    if (!rot_tensor || rot_tensor->dims().size() != 4) return false;
    const int64_t rotary = rot_tensor->dims()[3];
    operators::QwenRotaryParam param{g.GetTensor(input),g.GetTensor(a->inputs[1]),g.GetTensor(b->inputs[1]),
                                    g.GetTensor(terminal.outputs[0]),rotary};
    if (!operators::ValidateQwenFused(param) || (!partial && rotary != param.input->dims()[3]) ||
        !Attribute(g,*halves,"split_sizes",std::vector<int64_t>{rotary/2,rotary/2})) return false;
    auto rot_shape = param.input->dims().data(); rot_shape[3] = rotary;
    auto half_shape = rot_shape; half_shape[3] /= 2;
    for (const auto& value : {halves->inputs[0],rotate->outputs[0],a->outputs[0],b->outputs[0],sum->outputs[0]})
        if (!Shape(g,value,rot_shape,DataType::BF16)) return false;
    for (const auto& value : {halves->outputs[0],halves->outputs[1],neg->outputs[0]})
        if (!Shape(g,value,half_shape,DataType::BF16)) return false;
    p->replacement = {terminal.name,"QwenRotary",{}, {input,a->inputs[1],b->inputs[1]},terminal.outputs,{}};
    p->replacement.attributes["rotary_dim"] = rotary;
    p->absorbed = {a->name,b->name,rotate->name,neg->name,halves->name};
    if (partial) {
        const int64_t pass = param.input->dims()[3]-rotary;
        auto pass_shape = param.input->dims().data(); pass_shape[3] = pass;
        if (!Shape(g,split->outputs[1],pass_shape,DataType::BF16) ||
            !Attribute(g,*split,"split_sizes",std::vector<int64_t>{rotary,pass})) return false;
        p->absorbed.push_back(sum->name); p->absorbed.push_back(split->name);
    }
    return Safe(g,*p);
}
// Extend arithmetic-only RoPE when its frequency chain is private. A shared
// position cast can remain alive while the fused kernel repeats that conversion.
bool ExtendRotaryPosition(const StaticGraph& g, Pattern* p) {
    const auto* cosine = Producer(g,p->replacement.inputs[1],"Cast");
    const auto* sine = Producer(g,p->replacement.inputs[2],"Cast");
    if (!Arity(cosine,1) || !Arity(sine,1) || !Attribute(g,*cosine,"to",int64_t{16}) ||
        !Attribute(g,*sine,"to",int64_t{16})) return false;
    const auto* cos = Producer(g,cosine->inputs[0],"Cos");
    const auto* sin = Producer(g,sine->inputs[0],"Sin");
    if (!Arity(cos,1) || !Arity(sin,1) || cos->inputs[0] != sin->inputs[0]) return false;
    const auto reshape = [](const StaticNode* n) {
        return n && !n->inputs.empty() && n->inputs.size() <= 2 && n->outputs.size() == 1;
    };
    const auto* freq4 = Producer(g,cos->inputs[0],"Reshape");
    if (!reshape(freq4)) return false;
    const auto* concat = Producer(g,freq4->inputs[0],"Concat");
    if (!Arity(concat,2) || concat->inputs[0] != concat->inputs[1] ||
        !Attribute(g,*concat,"axis",int64_t{1})) return false;
    const auto* freq = Producer(g,concat->inputs[0],"Mul");
    if (!Arity(freq,2)) return false;
    for (size_t m = 0; m < 2; ++m) {
        const auto* column = Producer(g,freq->inputs[m],"Reshape");
        if (!reshape(column)) continue;
        const auto* positions = Producer(g,column->inputs[0],"Add");
        if (!Arity(positions,2)) continue;
        for (size_t a = 0; a < 2; ++a) {
            const auto* position = Producer(g,positions->inputs[a],"Cast");
            if (!Arity(position,1) || !Attribute(g,*position,"to",int64_t{1})) continue;
            const int64_t r = std::get<int64_t>(p->replacement.attributes.at("rotary_dim"));
            operators::QwenRotaryPositionParam param{g.GetTensor(p->replacement.inputs[0]),
                g.GetTensor(position->inputs[0]),g.GetTensor(positions->inputs[1-a]),
                g.GetTensor(freq->inputs[1-m]),g.GetTensor(p->replacement.outputs[0]),r};
            if (!operators::ValidateQwenFused(param)) continue;
            const int64_t t = param.input->dims()[2];
            const std::vector<int64_t> trig{1,1,t,r};
            if (!Shape(g,position->outputs[0],{1},DataType::FP32) ||
                !Shape(g,positions->outputs[0],{t},DataType::FP32) ||
                !Shape(g,column->outputs[0],{t,1},DataType::FP32) ||
                !Shape(g,freq->outputs[0],{t,r/2},DataType::FP32) ||
                !Shape(g,concat->outputs[0],{t,r},DataType::FP32) ||
                !Shape(g,freq4->outputs[0],trig,DataType::FP32) ||
                !Shape(g,cos->outputs[0],trig,DataType::FP32) ||
                !Shape(g,sin->outputs[0],trig,DataType::FP32) ||
                !Shape(g,cosine->outputs[0],trig,DataType::BF16) ||
                !Shape(g,sine->outputs[0],trig,DataType::BF16)) continue;
            Pattern candidate = *p;
            candidate.replacement.op_type = "QwenRotaryPosition";
            candidate.replacement.inputs = {p->replacement.inputs[0],position->inputs[0],
                                           positions->inputs[1-a],freq->inputs[1-m]};
            for (const auto* n : {cosine,sine,cos,sin,freq4,concat,freq,column,positions,position})
                candidate.absorbed.push_back(n->name);
            bool quantized = false;
            for (const auto* n : {cosine,sine,cos,sin,freq4,concat,freq,column,positions,position})
                quantized |= g.GetTensor(n->outputs[0])->quantization().enabled;
            if (quantized) continue;
            if (!Safe(g,candidate)) {
                // Export deduplicates position casts across Q/K and layers.
                // Preserve that node for its other users, including diagnostics.
                candidate.absorbed.pop_back();
                if (!Safe(g,candidate)) continue;
            }
            *p = std::move(candidate); return true;
        }
    }
    return false;
}
int Apply(StaticGraph& graph, const Pattern& p) {
    if (p.merged_node.empty() ? !graph.ReplaceNodeDesc(p.replacement)
                             : !graph.ReplaceNodeDescAndAbsorbNode(p.replacement,p.merged_node)) return -1;
    auto remaining = p.absorbed;
    while (!remaining.empty()) {
        bool progress = false;
        for (auto it = remaining.begin(); it != remaining.end();) {
            const auto* node = graph.GetNode(*it);
            bool unused = node != nullptr;
            if (node) for (const auto& out : node->outputs) unused &= graph.GetUsers(out).empty();
            if (unused) {
                if (!graph.RemoveNode(*it)) return -1;
                it = remaining.erase(it); progress = true;
            } else ++it;
        }
        if (!progress) return -1;
    }
    return 0;
}
}  // namespace
const std::string& QwenCudaFusionPass::name() const {
    static const std::string value = "QwenCudaFusionPass"; return value;
}
int32_t QwenCudaFusionPass::Run(StaticGraph* graph) {
    if (!graph) return -1;
    if (!SupportsDevice(graph->KernelDevice())) return 0;
    auto model_name = graph->model().name+" "+graph->model().graph.name;
    std::transform(model_name.begin(),model_name.end(),model_name.begin(),[](unsigned char c) { return std::tolower(c); });
    if (model_name.find("qwen") == std::string::npos) return 0;
    // Snapshot names: rebuilding a matched operator invalidates node references.
    std::vector<std::string> names;
    for (const auto& node : graph->nodes()) if (!node.removed) names.push_back(node.name);
    for (const auto& name : names) {
        const auto* node = graph->GetNode(name);
        if (!node) continue;
        Pattern p;
        if ((MatchDecay(*graph,*node,&p) || MatchGatedNorm(*graph,*node,&p) || MatchCausalConv(*graph,*node,&p)) &&
            Apply(*graph,p) != 0) return -1;
    }
    // Match complete rotary chains before their internal multiplications.
    for (int phase = 0; phase < 3; ++phase) {
        auto ordered = names;
        if (phase == 0) std::reverse(ordered.begin(),ordered.end());
        for (const auto& name : ordered) {
            const auto* node = graph->GetNode(name);
            if (!node) continue;
            Pattern p;
            const bool matched = phase == 0 ? MatchRotary(*graph,*node,&p) : phase == 1 ? MatchL2(*graph,*node,&p)
                                                                                     : MatchUnaryMul(*graph,*node,&p);
            if (matched && phase == 0) ExtendRotaryPosition(*graph,&p);
            if (matched && Apply(*graph,p) != 0) return -1;
        }
    }
    return 0;
}
}  // namespace feather
