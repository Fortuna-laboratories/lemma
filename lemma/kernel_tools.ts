// Lemma is the RPC host. It checks against the live specialization and owns the last passing source.
import { readFile } from "node:fs/promises";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

export default function (pi: ExtensionAPI) {
    const budget = Number(process.env.LEMMA_PI_OUTPUT_TOKENS || 0);
    let outputTokens = 0;

    async function call(ctx: ExtensionContext, name: string, source = "") {
        if (ctx.mode !== "rpc") throw new Error("This tool requires a running Lemma compilation.");
        const reply = await ctx.ui.editor(name, source);
        if (!reply) throw new Error("The compiler disconnected.");
        const { ok, message } = JSON.parse(reply);
        if (!ok) throw new Error(message);
        return { content: [{ type: "text" as const, text: message }], details: {} };
    }

    pi.registerTool({
        name: "check_kernel", label: "Check kernel",
        description: "Check the complete candidate and remember it if it passes. In a flat CUDA workspace you can omit source to check candidate.cu.",
        parameters: Type.Object({ source: Type.Optional(Type.String()) }),
        executionMode: "sequential",
        async execute(_id, { source }, _signal, _update, ctx) {
            if (source === undefined) {
                if (!pi.getActiveTools().includes("read")) throw new Error("Pass the complete candidate in source.");
                source = await readFile("candidate.cu", "utf8");
            }
            return call(ctx, "check_kernel", source);
        },
    });
    pi.registerTool({
        name: "submit_kernel", label: "Submit kernel",
        description: "Save the last passing check as the current submission. You can continue checking candidates and submit again before finishing.",
        parameters: Type.Object({}, { additionalProperties: false }),
        executionMode: "sequential",
        async execute(_id, _params, _signal, _update, ctx) {
            return call(ctx, "submit_kernel");
        },
    });
    pi.registerTool({
        name: "propose_proof", label: "Propose proof",
        description: "Materialize Lemma's editable Tier 1 prover files in .lemma/prover/ and enable them for this session when a valid kernel hits a verifier false negative. Local results with edits are only as trustworthy as those edits; Tier 1 PRs are checked against stock trusted code in CI.",
        parameters: Type.Object({ overwrite: Type.Optional(Type.Boolean()) }, { additionalProperties: false }),
        executionMode: "sequential",
        async execute(_id, { overwrite }, _signal, _update, ctx) {
            return call(ctx, "propose_proof", JSON.stringify({ overwrite: Boolean(overwrite) }));
        },
    });
    pi.on("turn_end", (event, ctx) => {
        if (!budget || event.message.role !== "assistant") return;
        const used = event.message.usage.output;
        outputTokens += used;
        if (outputTokens >= budget || (used === 0 && event.toolResults.length > 0)) {
            const reason = outputTokens >= budget
                ? `used ${outputTokens} of ${budget} model output tokens`
                : "provider did not report output-token usage";
            ctx.ui.setStatus("lemma-budget", reason);
            ctx.abort();
        }
    });
}
