import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const googleGenAiMock = vi.hoisted(() => ({
	constructorCalls: [] as Array<Record<string, unknown>>,
	generateBehavior: null as ((clientIndex: number) => Promise<AsyncGenerator<unknown>>) | null,
}));

vi.mock("@google/genai", () => {
	class GoogleGenAI {
		models: { generateContentStream: () => Promise<AsyncGenerator<unknown>> };

		constructor(config: Record<string, unknown>) {
			const clientIndex = googleGenAiMock.constructorCalls.length;
			googleGenAiMock.constructorCalls.push(config);
			this.models = {
				generateContentStream: async () => {
					if (googleGenAiMock.generateBehavior) {
						return googleGenAiMock.generateBehavior(clientIndex);
					}
					return (async function* () {
						yield {
							responseId: `vertex-resp-${clientIndex}`,
							candidates: [{ content: { parts: [{ text: `client-${clientIndex}` }] }, finishReason: "STOP" }],
							usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
						};
					})();
				},
			};
		}
	}

	return {
		FinishReason: {
			STOP: "STOP",
			MAX_TOKENS: "MAX_TOKENS",
			CONTINUATION: "CONTINUATION",
		},
		GoogleGenAI,
		ResourceScope: {
			COLLECTION: "COLLECTION",
		},
		ThinkingLevel: {
			THINKING_LEVEL_UNSPECIFIED: "THINKING_LEVEL_UNSPECIFIED",
			MINIMAL: "MINIMAL",
			LOW: "LOW",
			MEDIUM: "MEDIUM",
			HIGH: "HIGH",
		},
	};
});

import { clearGoogleVertexClientCache, stream as streamGoogleVertex } from "../src/api/google-vertex.ts";
import { getModel, normalizeContext } from "../src/compat.ts";
import type { FetchFunction, Model } from "../src/types.ts";

const model = getModel("google-vertex", "gemini-3-flash-preview");
const context = normalizeContext({
	messages: [{ role: "user", content: "hello", timestamp: Date.now() }],
});

describe("google-vertex client cache", () => {
	beforeEach(() => {
		clearGoogleVertexClientCache();
		googleGenAiMock.constructorCalls.length = 0;
		googleGenAiMock.generateBehavior = null;
	});

	afterEach(() => {
		vi.useRealTimers();
		vi.unstubAllEnvs();
		clearGoogleVertexClientCache();
	});

	it("reuses the same GoogleGenAI client across repeated ADC calls", async () => {
		const first = await streamGoogleVertex(model, context, {
			project: "proj-a",
			location: "us-central1",
		}).result();
		const second = await streamGoogleVertex(model, context, {
			project: "proj-a",
			location: "us-central1",
		}).result();

		expect(first.stopReason).toBe("stop");
		expect(second.stopReason).toBe("stop");
		expect(googleGenAiMock.constructorCalls).toHaveLength(1);
	});

	it("reuses the same GoogleGenAI client across repeated API key calls", async () => {
		await streamGoogleVertex(model, context, { apiKey: "AIzaSyExampleKey12345" }).result();
		await streamGoogleVertex(model, context, { apiKey: "AIzaSyExampleKey12345" }).result();

		expect(googleGenAiMock.constructorCalls).toHaveLength(1);
	});

	it("separates clients when project, location, key file, baseUrl, headers, or fetch differ", async () => {
		const customModel: Model<"google-vertex"> = { ...model, baseUrl: "https://proxy.example.com" };
		const fetchA: FetchFunction = (input, init) => globalThis.fetch(input, init);
		const fetchB: FetchFunction = (input, init) => globalThis.fetch(input, init);

		await streamGoogleVertex(model, context, { project: "proj-a", location: "us-central1" }).result();
		await streamGoogleVertex(model, context, { project: "proj-b", location: "us-central1" }).result();
		await streamGoogleVertex(model, context, { project: "proj-a", location: "europe-west1" }).result();
		await streamGoogleVertex(model, context, {
			project: "proj-a",
			location: "us-central1",
			env: { GOOGLE_APPLICATION_CREDENTIALS: "/tmp/creds-a.json" },
		}).result();
		await streamGoogleVertex(customModel, context, { project: "proj-a", location: "us-central1" }).result();
		await streamGoogleVertex(model, context, {
			project: "proj-a",
			location: "us-central1",
			headers: { "x-trace": "1" },
		}).result();
		await streamGoogleVertex(model, context, {
			project: "proj-a",
			location: "us-central1",
			fetch: fetchA,
		}).result();
		await streamGoogleVertex(model, context, {
			project: "proj-a",
			location: "us-central1",
			fetch: fetchB,
		}).result();

		expect(googleGenAiMock.constructorCalls).toHaveLength(8);
	});

	it("evicts the cached client when a pre-stream auth error occurs", async () => {
		let calls = 0;
		googleGenAiMock.generateBehavior = async (clientIndex) => {
			calls++;
			if (calls === 2) {
				throw Object.assign(new Error("Request had invalid authentication credentials (UNAUTHENTICATED)."), {
					status: 401,
				});
			}
			return (async function* () {
				yield {
					responseId: `vertex-resp-${clientIndex}`,
					candidates: [{ content: { parts: [{ text: `client-${clientIndex}` }] }, finishReason: "STOP" }],
					usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
				};
			})();
		};

		const first = await streamGoogleVertex(model, context, { project: "proj-a", location: "us-central1" }).result();
		expect(first.stopReason).toBe("stop");
		expect(googleGenAiMock.constructorCalls).toHaveLength(1);

		const failed = await streamGoogleVertex(model, context, { project: "proj-a", location: "us-central1" }).result();
		expect(failed.stopReason).toBe("error");
		expect(googleGenAiMock.constructorCalls).toHaveLength(1);

		const recovered = await streamGoogleVertex(model, context, {
			project: "proj-a",
			location: "us-central1",
		}).result();
		expect(recovered.stopReason).toBe("stop");
		expect(recovered.content[0]).toEqual({ type: "text", text: "client-1" });
		expect(googleGenAiMock.constructorCalls).toHaveLength(2);
	});

	it("evicts cached clients after idle timeout and LRU capacity", async () => {
		vi.useFakeTimers();

		await streamGoogleVertex(model, context, { project: "proj-a", location: "us-central1" }).result();
		expect(googleGenAiMock.constructorCalls).toHaveLength(1);

		await vi.advanceTimersByTimeAsync(10 * 60 * 1000);
		await streamGoogleVertex(model, context, { project: "proj-a", location: "us-central1" }).result();
		expect(googleGenAiMock.constructorCalls).toHaveLength(2);

		googleGenAiMock.constructorCalls.length = 0;
		for (let i = 0; i < 17; i++) {
			await streamGoogleVertex(model, context, { project: `proj-${i}`, location: "us-central1" }).result();
		}
		expect(googleGenAiMock.constructorCalls).toHaveLength(17);

		// proj-0 was evicted (capacity 16); re-requesting it creates a fresh client.
		await streamGoogleVertex(model, context, { project: "proj-0", location: "us-central1" }).result();
		expect(googleGenAiMock.constructorCalls).toHaveLength(18);
	});
});
