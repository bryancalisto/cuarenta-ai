/**
 * A websocket that survives losing its network.
 *
 * WHY THIS EXISTS: a phone locks its screen, a train enters a tunnel, wifi hands over to
 * cellular — and the socket the browser is holding simply stops working. Browsers do not fire
 * `onclose` for that: the object can sit in `readyState === OPEN` for minutes while nothing
 * flows. Every symptom in the old UI ("the connection is lost and the game never comes back")
 * came from having no way to notice that, and no path back if it were noticed.
 *
 * THE THREE PIECES
 *   1. HEARTBEAT. Every `PING_INTERVAL_MS` we send `{type:"ping"}`; the server answers `pong`.
 *      If nothing has arrived for `SILENCE_TIMEOUT_MS`, the socket is declared dead and closed
 *      — that is what turns a half-open connection into an `onclose` we can act on.
 *   2. RECONNECT with exponential backoff and jitter, forever, until `stop()` is called. A
 *      fresh ticket is fetched per attempt (they are single-purpose and short-lived), so a
 *      reconnect never depends on a stale credential.
 *   3. WAKE-UPS. `visibilitychange` (the user unlocked the phone, switched back to the tab) and
 *      `online` (the network came back) retry IMMEDIATELY instead of waiting out the backoff,
 *      because those are exactly the moments the user is looking at the screen.
 *
 * RESYNC IS THE SERVER'S JOB, NOT OURS: after a reconnect we re-send `game.subscribe`, and the
 * server answers with the whole `game.snapshot`. There is no state to replay or diff on the
 * client, which is why this stays a hundred-ish lines rather than a sync engine.
 */

import type { Game } from './api';

export type SocketStatus = 'idle' | 'connecting' | 'open' | 'reconnecting';

export interface GameSocketHandlers {
	/** A fresh single-use websocket ticket. Called once per connection attempt. */
	getTicket: () => Promise<string>;
	/** Builds the socket for a ticket. Passed in so the API base URL stays in `api.ts`. */
	createSocket: (ticket: string) => WebSocket;
	/** A full game snapshot: on (re)connect this is the resync. */
	onSnapshot: (game: Game) => void;
	/** Server-side rejection (`{type:"error"}`), e.g. "game not found". */
	onError: (message: string) => void;
	/** Status transitions, for the "Disconnected" indicator. */
	onStatus: (status: SocketStatus) => void;
}

type WsMessage = {
	type?: string;
	game?: Game;
	error?: { code?: number; message?: string };
};

const PING_INTERVAL_MS = 20_000;
const SILENCE_TIMEOUT_MS = 45_000;
const BASE_RETRY_MS = 500;
const MAX_RETRY_MS = 8_000;
/** The first attempt is not a "reconnect": the UI should not shout about a normal start. */
const FIRST_ATTEMPT = 0;

export class GameSocket {
	private handlers: GameSocketHandlers;
	private ws: WebSocket | null = null;
	private gameId = '';
	/** True between `start()` and `stop()`: a closed socket with this set is retried. */
	private wanted = false;
	private attempts = 0;
	private retryTimer: ReturnType<typeof setTimeout> | null = null;
	private pingTimer: ReturnType<typeof setInterval> | null = null;
	private lastMessageAt = 0;
	private listenersAttached = false;

	constructor(handlers: GameSocketHandlers) {
		this.handlers = handlers;
	}

	/** Begin connecting and keep the connection alive until `stop()`. */
	start(gameId: string): void {
		this.gameId = gameId;
		this.wanted = true;
		this.attachWindowListeners();
		// Already connecting or connected: just point it at the new game. Every subscribe site in
		// the UI calls this, and some of them run while a connection is still being established —
		// opening a second socket there would leak one per call.
		if (this.ws) {
			if (this.ws.readyState === WebSocket.OPEN) this.sendSubscribe();
			return;
		}
		if (this.retryTimer) return; // a retry is already scheduled; it will pick up `gameId`
		this.attempts = FIRST_ATTEMPT;
		void this.connect();
	}

	/** Point the socket at another game (or clear it), keeping the connection up. */
	subscribe(gameId: string): void {
		this.gameId = gameId;
		if (this.ws && this.ws.readyState === WebSocket.OPEN) this.sendSubscribe();
	}

	/** Send a game action. Returns false when the socket is not usable right now. */
	send(message: unknown): boolean {
		if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
		try {
			this.ws.send(JSON.stringify(message));
			return true;
		} catch {
			return false;
		}
	}

	get isOpen(): boolean {
		return !!this.ws && this.ws.readyState === WebSocket.OPEN;
	}

	/** Stop retrying and close: logging out, leaving the table, a canceled game. */
	stop(): void {
		this.wanted = false;
		this.clearTimers();
		this.handlers.onStatus('idle');
		const ws = this.ws;
		this.ws = null;
		if (ws) {
			ws.onopen = ws.onmessage = ws.onerror = ws.onclose = null;
			try {
				ws.close();
			} catch {
				/* already gone */
			}
		}
	}

	// ---------------------------------------------------------------- internals

	private async connect(): Promise<void> {
		if (!this.wanted) return;
		this.handlers.onStatus(this.attempts === FIRST_ATTEMPT ? 'connecting' : 'reconnecting');

		let ticket: string;
		try {
			ticket = await this.handlers.getTicket();
		} catch {
			// No ticket means the token is gone or the API is unreachable: retry like any other
			// failure rather than dropping the connection for good.
			this.scheduleRetry();
			return;
		}
		if (!this.wanted) return;

		let ws: WebSocket;
		try {
			ws = this.handlers.createSocket(ticket);
		} catch {
			this.scheduleRetry();
			return;
		}
		this.ws = ws;

		ws.onopen = () => {
			this.attempts = FIRST_ATTEMPT;
			this.lastMessageAt = Date.now();
			this.handlers.onStatus('open');
			this.startHeartbeat();
			this.sendSubscribe();
		};

		ws.onmessage = (event: MessageEvent) => {
			this.lastMessageAt = Date.now();
			let payload: WsMessage | null = null;
			try {
				payload = JSON.parse(String(event.data)) as WsMessage;
			} catch {
				return;
			}
			if (!payload) return;
			// `pong` is the heartbeat's answer; `connection.ready` is the server's hello. Both are
			// liveness only — the timestamp above is what they are for.
			if (payload.type === 'pong' || payload.type === 'connection.ready') return;
			if (payload.type === 'game.snapshot' && payload.game) {
				this.handlers.onSnapshot(payload.game);
				return;
			}
			if (payload.type === 'error') {
				this.handlers.onError(payload.error?.message ?? 'Unknown server error');
			}
		};

		ws.onerror = () => {
			// An `error` is always followed by `close`, which schedules the retry; ignoring it here
			// just keeps the console clean.
		};

		ws.onclose = () => {
			this.clearHeartbeat();
			if (this.ws === ws) this.ws = null;
			this.scheduleRetry();
		};
	}

	private sendSubscribe(): void {
		if (!this.gameId) return;
		this.send({ type: 'game.subscribe', payload: { gameId: this.gameId } });
	}

	private startHeartbeat(): void {
		this.clearHeartbeat();
		this.pingTimer = setInterval(() => {
			if (Date.now() - this.lastMessageAt > SILENCE_TIMEOUT_MS) {
				// Half-open connection: closing is what produces the `onclose` that reconnects.
				try {
					this.ws?.close();
				} catch {
					/* already gone */
				}
				// If the socket refuses to emit `close` (a browser bug we cannot rule out), schedule
				// the retry ourselves; `scheduleRetry` is idempotent while a timer is pending.
				this.scheduleRetry();
				return;
			}
			this.send({ type: 'ping', payload: {} });
		}, PING_INTERVAL_MS);
	}

	private clearHeartbeat(): void {
		if (this.pingTimer) clearInterval(this.pingTimer);
		this.pingTimer = null;
	}

	private clearTimers(): void {
		this.clearHeartbeat();
		if (this.retryTimer) clearTimeout(this.retryTimer);
		this.retryTimer = null;
	}

	private scheduleRetry(): void {
		if (!this.wanted || this.retryTimer || this.ws) return;
		this.handlers.onStatus('reconnecting');
		const exponential = Math.min(MAX_RETRY_MS, BASE_RETRY_MS * 2 ** this.attempts);
		// Jitter, so a server restart does not get every client back at the same millisecond.
		const delay = exponential * (0.5 + Math.random() * 0.5);
		this.attempts += 1;
		this.retryTimer = setTimeout(() => {
			this.retryTimer = null;
			void this.connect();
		}, delay);
	}

	/** Retry right now, e.g. because the tab became visible again. */
	private retryNow(): void {
		if (!this.wanted) return;
		if (this.isOpen) {
			// Still (apparently) open after being hidden: prove it with a ping; the heartbeat's
			// silence timeout is what will catch it if the socket is actually dead.
			this.send({ type: 'ping', payload: {} });
			return;
		}
		if (this.retryTimer) {
			clearTimeout(this.retryTimer);
			this.retryTimer = null;
		}
		this.attempts = FIRST_ATTEMPT;
		void this.connect();
	}

	private attachWindowListeners(): void {
		if (this.listenersAttached || typeof window === 'undefined') return;
		this.listenersAttached = true;
		document.addEventListener('visibilitychange', () => {
			if (document.visibilityState === 'visible') this.retryNow();
		});
		window.addEventListener('online', () => this.retryNow());
	}
}
