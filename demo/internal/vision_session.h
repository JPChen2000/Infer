// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef FEATHER_DEMO_INTERNAL_VISION_SESSION_H
#define FEATHER_DEMO_INTERNAL_VISION_SESSION_H

#include "core/execution_plan.h"

namespace feather::demo::internal {

inline Status WarmupVisionSession(ExecutionSession& session, const model::GraphDesc& graph,
                                  const std::string& output_name) {
    auto& runtime = session.runtime();
    auto& backend = runtime.Backend();
    for (const auto& value : graph.values) {
        if (!value.constant) continue;
        auto weight = runtime.GetTensor(value.tensor.name);
        if (!weight)
            return Status::Error(StatusCode::kNotFound, "missing warmup weight: " + value.tensor.name);
        const auto status = backend.Upload(*weight);
        if (!status.ok()) return status.WithContext("warmup weight=" + value.tensor.name);
    }
    auto status = session.Synchronize();
    if (status.ok()) status = session.Run();
    if (status.ok()) status = session.Synchronize();
    if (!status.ok()) return status;
    if (auto output = runtime.GetTensor(output_name)) backend.Release(*output);
    return Status::Ok();
}

}  // namespace feather::demo::internal

#endif  // FEATHER_DEMO_INTERNAL_VISION_SESSION_H
