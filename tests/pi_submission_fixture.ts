// A scripted, offline model for exercising the installed Pi CLI and Lemma's real tools.
import { createFauxCore, fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function (pi: ExtensionAPI) {
    const model = createFauxCore({ provider: "lemma-fixture", models: [{ id: "local" }] });
    const check = (source: string) => fauxAssistantMessage(
        fauxToolCall("check_kernel", { source }), { stopReason: "toolUse" },
    );
    const submit = () => fauxAssistantMessage(fauxToolCall("submit_kernel", {}), { stopReason: "toolUse" });
    model.setResponses([check("A"), submit(), check("B"), submit(), check("C"), fauxAssistantMessage("Finished")]);
    pi.registerProvider(model.provider, {
        baseUrl: model.models[0].baseUrl, apiKey: "fixture", api: model.api,
        models: model.models, streamSimple: model.streamSimple,
    });
}
