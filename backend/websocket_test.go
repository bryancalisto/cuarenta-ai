package cua

import (
	"context"
	"cua/internal/auth"
	"cua/internal/models"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/benbjohnson/clock"
	"github.com/gin-gonic/gin"
	"github.com/gorilla/websocket"
)

// The WebSocket contract the browser depends on to stay connected across a phone sleeping,
// a network changing, or the tab being backgrounded:
//
//  1. a ticket authenticates the upgrade, and it keeps working long enough for a slow handshake;
//  2. `connection.ready` on connect, and `game.snapshot` after `game.subscribe` — that snapshot
//     IS the resync, which is why a reconnect needs no state replay;
//  3. `ping` -> `pong`, which lets the CLIENT tell a live socket from one that merely says OPEN;
//  4. reconnecting with a FRESH ticket works while the old socket is still open, because the
//     server keys subscriptions by client, not by (user, game), and a dead socket is pruned on
//     its own.
// newWsTestServer returns the database and an HTTP server that actually routes /api/ws.
func newWsTestServer(t *testing.T) (Database, *httptest.Server) {
	t.Helper()
	mockClock := clock.NewMock()
	db := NewMemDatabase(context.Background(), mockClock)
	server := NewServer(gin.New(), mockClock, db, auth.NewAuthService(), nil, nil, nil)
	server.r.GET("/api/ws", server.WsCtl)
	ts := httptest.NewServer(server.r)
	t.Cleanup(ts.Close)
	return db, ts
}

func wsDial(t *testing.T, baseURL, ticket, gameId string) *websocket.Conn {
	t.Helper()
	url := "ws" + strings.TrimPrefix(baseURL, "http") + "/api/ws?ticket=" + ticket
	if gameId != "" {
		url += "&gameId=" + gameId
	}
	conn, _, err := websocket.DefaultDialer.Dial(url, nil)
	if err != nil {
		t.Fatalf("dial %s: %v", url, err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	return conn
}

// readMessage reads one server message, failing the test if none arrives in time.
func readMessage(t *testing.T, conn *websocket.Conn) wsServerMessage {
	t.Helper()
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	var message wsServerMessage
	if err := conn.ReadJSON(&message); err != nil {
		t.Fatalf("read: %v", err)
	}
	return message
}

func isType(message wsServerMessage, want string) bool { return message.Type == want }

func TestWebSocketConnectionLifecycle(t *testing.T) {
	gin.SetMode(gin.TestMode)
	db, realServer := newWsTestServer(t)
	game, err := db.CreateGame("user-1", models.HumanPlayer{UserId: "user-1", Username: "Ana",
		Index: 1, Team: 1})
	if err != nil {
		t.Fatalf("create game: %v", err)
	}

	t.Run("an unknown ticket is refused before the upgrade", func(t *testing.T) {
		resp, err := http.Get(realServer.URL + "/api/ws?ticket=nope")
		if err != nil {
			t.Fatalf("get: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("expected 401, got %d", resp.StatusCode)
		}
	})

	t.Run("connect, subscribe, resync, heartbeat", func(t *testing.T) {
		ticket := db.CreateWsTicket("user-1")
		conn := wsDial(t, realServer.URL, ticket.Code, "")

		if message := readMessage(t, conn); !isType(message, "connection.ready") {
			t.Fatalf("expected connection.ready, got %q", message.Type)
		}

		subscribe, _ := json.Marshal(M{"gameId": game.Id})
		if err := conn.WriteJSON(M{"type": "game.subscribe", "payload": json.RawMessage(subscribe)}); err != nil {
			t.Fatalf("subscribe: %v", err)
		}
		message := readMessage(t, conn)
		if !isType(message, "game.snapshot") {
			t.Fatalf("expected game.snapshot, got %q", message.Type)
		}
		if message.Game == nil || message.Game.Id != game.Id {
			t.Fatalf("snapshot carries the wrong game: %+v", message.Game)
		}

		if err := conn.WriteJSON(M{"type": "ping", "payload": json.RawMessage("{}")}); err != nil {
			t.Fatalf("ping: %v", err)
		}
		if message := readMessage(t, conn); !isType(message, "pong") {
			t.Fatalf("expected pong, got %q", message.Type)
		}
	})

	t.Run("a reconnect with a fresh ticket works while the old socket is open", func(t *testing.T) {
		first := wsDial(t, realServer.URL, db.CreateWsTicket("user-1").Code, game.Id)
		second := wsDial(t, realServer.URL, db.CreateWsTicket("user-1").Code, game.Id)

		// Both receive their own ready + snapshot: the hub keys on the client, so the new socket
		// does not have to wait for the old one to time out.
		for _, conn := range []*websocket.Conn{first, second} {
			sawSnapshot := false
			for i := 0; i < 4 && !sawSnapshot; i++ {
				switch message := readMessage(t, conn); message.Type {
				case "game.snapshot":
					sawSnapshot = message.Game != nil && message.Game.Id == game.Id
				case "connection.ready":
				}
			}
			if !sawSnapshot {
				t.Fatal("a reconnecting client did not receive the game snapshot")
			}
		}
	})

	t.Run("closing one socket does not disturb the other", func(t *testing.T) {
		a := wsDial(t, realServer.URL, db.CreateWsTicket("user-1").Code, game.Id)
		b := wsDial(t, realServer.URL, db.CreateWsTicket("user-1").Code, game.Id)
		_ = a.Close()

		// b must still be answered after a's socket goes away (the hub drops a, not the game).
		if err := b.WriteJSON(M{"type": "ping", "payload": json.RawMessage("{}")}); err != nil {
			t.Fatalf("ping after peer close: %v", err)
		}
		for i := 0; i < 4; i++ {
			if message := readMessage(t, b); isType(message, "pong") {
				return
			}
		}
		t.Fatal("the surviving socket stopped answering")
	})
}

// A ticket must survive a slow handshake (a mobile network can take seconds between "fetch a
// ticket" and "open the socket"), while still expiring on its own.
func TestWsTicketTailSurvivesASlowHandshake(t *testing.T) {
	mockClock := clock.NewMock()
	db := NewMemDatabase(context.Background(), mockClock)
	_ = db.Setup()

	ticket := db.CreateWsTicket("user-1")

	mockClock.Add(5 * time.Second) // longer than the old 3 s window
	if _, ok := db.ValidateWsTicket(ticket.Code); !ok {
		t.Fatal("a 5 s old ticket must still be valid: reconnects on a slow network failed on this")
	}

	mockClock.Add(2 * time.Minute) // past the new window
	if _, ok := db.ValidateWsTicket(ticket.Code); ok {
		t.Fatal("an expired ticket must not be accepted")
	}
}
