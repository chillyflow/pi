import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

type MiddlewareNext = (args: { request: { headers: Record<string, string> } }) => Promise<{ response?: unknown }>;
type MiddlewareHandler = (next: MiddlewareNext) => MiddlewareNext;

interface ClientRecord {
	config: Record<string, unknown>;
	destroyed: boolean;
}

const bedrockMock = vi.hoisted(() => ({
	clients: [] as ClientRecord[],
	sendBehavior: null as
		| ((
				clientIndex: number,
				command: { input: unknown; runMiddleware: () => Promise<Record<string, string>> },
		  ) => Promise<unknown>)
		| null,
}));

vi.mock("@aws-sdk/client-bedrock-runtime", () => {
	class BedrockRuntimeServiceException extends Error {
		$metadata: { httpStatusCode?: number; requestId?: string };

		constructor(opts: { name?: string; message?: string; statusCode?: number }) {
			super(opts.message ?? opts.name ?? "Bedrock error");
			this.name = opts.name ?? "BedrockRuntimeServiceException";
			this.$metadata = { httpStatusCode: opts.statusCode };
		}
	}

	class ConverseStreamCommand {
		readonly input: unknown;
		private readonly middlewares: Array<{ handler: MiddlewareHandler; step?: string }> = [];
		middlewareStack = {
			add: (handler: MiddlewareHandler, opts: { step?: string }) => {
				this.middlewares.push({ handler, step: opts.step });
			},
		};

		constructor(input: unknown) {
			this.input = input;
		}

		async runMiddleware(): Promise<Record<string, string>> {
			const args = { request: { headers: {} as Record<string, string> } };
			let fn: MiddlewareNext = async () => ({
				response: { statusCode: 200, headers: { "x-req": "ok" } },
			});
			for (let i = this.middlewares.length - 1; i >= 0; i--) {
				const entry = this.middlewares[i];
				if (entry) {
					const prev = fn;
					fn = entry.handler(prev);
				}
			}
			await fn(args);
			return args.request.headers;
		}
	}

	class BedrockRuntimeClient {
		private readonly clientIndex: number;

		constructor(config: Record<string, unknown>) {
			this.clientIndex = bedrockMock.clients.length;
			bedrockMock.clients.push({ config, destroyed: false });
		}

		destroy(): void {
			bedrockMock.clients[this.clientIndex].destroyed = true;
		}

		async send(command: ConverseStreamCommand): Promise<unknown> {
			if (bedrockMock.sendBehavior) {
				return bedrockMock.sendBehavior(this.clientIndex, command);
			}
			await command.runMiddleware();
			return {
				$metadata: { httpStatusCode: 200, requestId: "req-1" },
				stream: (async function* () {
					yield { messageStart: { role: "assistant" } };
					yield { contentBlockDelta: { contentBlockIndex: 0, delta: { text: "ok" } } };
					yield { messageStop: { stopReason: "end_turn" } };
				})(),
			};
		}
	}

	return {
		BedrockRuntimeClient,
		BedrockRuntimeServiceException,
		ConverseStreamCommand,
		StopReason: {
			END_TURN: "end_turn",
			STOP_SEQUENCE: "stop_sequence",
			MAX_TOKENS: "max_tokens",
			MODEL_CONTEXT_WINDOW_EXCEEDED: "model_context_window_exceeded",
			TOOL_USE: "tool_use",
		},
		CachePointType: { DEFAULT: "default" },
		CacheTTL: { ONE_HOUR: "ONE_HOUR" },
		ConversationRole: { ASSISTANT: "assistant", USER: "user" },
		ImageFormat: { JPEG: "jpeg", PNG: "png", GIF: "gif", WEBP: "webp" },
		ToolResultStatus: { ERROR: "error", SUCCESS: "success" },
	};
});

import { clearBedrockClientCache, stream as streamBedrock } from "../src/api/bedrock-converse-stream.ts";
import { getBuiltinModel } from "../src/providers/all.ts";
import { normalizeContext } from "../src/utils/transcript.ts";

const context = normalizeContext({
	messages: [{ role: "user", content: "hello", timestamp: 1 }],
});

function getModel() {
	return getBuiltinModel("amazon-bedrock", "us.anthropic.claude-opus-4-8");
}

// Regression tests for #11527 (BedrockRuntimeClient reuse across turns) and #11221 (expired credential eviction).
describe("bedrock client cache", () => {
	beforeEach(() => {
		clearBedrockClientCache();
		bedrockMock.clients.length = 0;
		bedrockMock.sendBehavior = null;
	});

	afterEach(() => {
		vi.useRealTimers();
		vi.unstubAllEnvs();
		clearBedrockClientCache();
	});

	it("reuses the same BedrockRuntimeClient across calls with matching configuration", async () => {
		const model = getModel();

		const first = await streamBedrock(model, context, { cacheRetention: "none", region: "us-east-1" }).result();
		const second = await streamBedrock(model, context, { cacheRetention: "none", region: "us-east-1" }).result();

		expect(first.stopReason).toBe("stop");
		expect(second.stopReason).toBe("stop");
		expect(bedrockMock.clients).toHaveLength(1);
	});

	it("separates cached clients when region, profile, bearer token, or proxy differ", async () => {
		const model = getModel();

		await streamBedrock(model, context, { cacheRetention: "none", region: "us-east-1" }).result();
		await streamBedrock(model, context, { cacheRetention: "none", region: "us-west-2" }).result();
		await streamBedrock(model, context, { cacheRetention: "none", region: "us-east-1", profile: "work" }).result();
		await streamBedrock(model, context, {
			cacheRetention: "none",
			region: "us-east-1",
			bearerToken: "tok-1",
		}).result();
		await streamBedrock(model, context, {
			cacheRetention: "none",
			region: "us-east-1",
			env: { HTTPS_PROXY: "http://127.0.0.1:8080" },
		}).result();
		// Same region again hits the existing cache entry.
		await streamBedrock(model, context, { cacheRetention: "none", region: "us-east-1" }).result();

		expect(bedrockMock.clients).toHaveLength(5);
	});

	it("isolates custom headers and onResponse callbacks per command when sharing a cached client", async () => {
		const model = getModel();
		const capturedHeaders: Array<Record<string, string>> = [];
		const responsesA: number[] = [];
		const responsesB: number[] = [];

		bedrockMock.sendBehavior = async (_index, command) => {
			capturedHeaders.push(await command.runMiddleware());
			return {
				$metadata: { httpStatusCode: 200, requestId: "req-1" },
				stream: (async function* () {
					yield { messageStart: { role: "assistant" } };
					yield { messageStop: { stopReason: "end_turn" } };
				})(),
			};
		};

		await streamBedrock(model, context, {
			cacheRetention: "none",
			region: "us-east-1",
			headers: { "x-req-id": "one", "x-only-first": "1" },
			onResponse: (res) => {
				responsesA.push(res.status);
			},
		}).result();

		await streamBedrock(model, context, {
			cacheRetention: "none",
			region: "us-east-1",
			headers: { "x-req-id": "two" },
			onResponse: (res) => {
				responsesB.push(res.status);
			},
		}).result();

		expect(bedrockMock.clients).toHaveLength(1);
		expect(capturedHeaders[0]).toEqual({ "x-req-id": "one", "x-only-first": "1" });
		expect(capturedHeaders[1]).toEqual({ "x-req-id": "two" });
		expect(responsesA).toEqual([200]);
		expect(responsesB).toEqual([200]);
	});

	it("evicts a reused client on ExpiredTokenException and retries once with a fresh client", async () => {
		const model = getModel();
		let calls = 0;

		bedrockMock.sendBehavior = async (clientIndex) => {
			calls++;
			if (calls === 2) {
				const err = new Error("The security token included in the request is expired");
				err.name = "ExpiredTokenException";
				throw err;
			}
			return {
				$metadata: { httpStatusCode: 200, requestId: `req-${clientIndex}` },
				stream: (async function* () {
					yield { messageStart: { role: "assistant" } };
					yield { contentBlockDelta: { contentBlockIndex: 0, delta: { text: `client-${clientIndex}` } } };
					yield { messageStop: { stopReason: "end_turn" } };
				})(),
			};
		};

		const first = await streamBedrock(model, context, { cacheRetention: "none", region: "us-east-1" }).result();
		expect(first.stopReason).toBe("stop");
		expect(bedrockMock.clients).toHaveLength(1);

		const second = await streamBedrock(model, context, { cacheRetention: "none", region: "us-east-1" }).result();
		expect(second.stopReason).toBe("stop");
		expect(second.content[0]).toEqual({ type: "text", text: "client-1" });
		expect(bedrockMock.clients).toHaveLength(2);
		expect(bedrockMock.clients[0].destroyed).toBe(true);
		expect(bedrockMock.clients[1].destroyed).toBe(false);
		expect(bedrockMock.clients[1].config.credentialDefaultProvider).toBeTypeOf("function");
	});

	it("evicts and destroys cached clients after the idle timeout and when exceeding capacity", async () => {
		vi.useFakeTimers();
		const model = getModel();

		await streamBedrock(model, context, { cacheRetention: "none", region: "us-east-1" }).result();
		expect(bedrockMock.clients).toHaveLength(1);
		expect(bedrockMock.clients[0].destroyed).toBe(false);

		await vi.advanceTimersByTimeAsync(10 * 60 * 1000);
		expect(bedrockMock.clients[0].destroyed).toBe(true);

		await streamBedrock(model, context, { cacheRetention: "none", region: "us-east-1" }).result();
		expect(bedrockMock.clients).toHaveLength(2);

		clearBedrockClientCache();
		expect(bedrockMock.clients[1].destroyed).toBe(true);

		bedrockMock.clients.length = 0;
		for (let i = 0; i < 17; i++) {
			await streamBedrock(model, context, { cacheRetention: "none", region: `region-${i}` }).result();
		}
		expect(bedrockMock.clients).toHaveLength(17);
		expect(bedrockMock.clients[0].destroyed).toBe(true);
		expect(bedrockMock.clients[1].destroyed).toBe(false);
	});
});
