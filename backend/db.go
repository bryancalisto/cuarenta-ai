package cua

import (
	"context"
	"crypto/rand"
	"cua/internal/config"
	"cua/internal/models"
	"encoding/gob"
	"errors"
	"fmt"
	"log"
	"math/big"
	"os"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/benbjohnson/clock"
)

type Database interface {
	WriteToDisk() error
	LoadFromDisk(path ...string) error
	AddUser(user models.User) error
	FindUserByUsername(username string) (models.User, bool)
	GetUser(userId string) (models.User, bool)
	Users() []models.User
	GetGame(gameId string) (models.Game, bool)
	Games() []models.Game
	CreateGame(creatorId string, player models.HumanPlayer) (models.Game, error)
	UpdateGame(gameId string, game models.Game) error
	JoinGame(gameId string, player models.HumanPlayer) (models.Game, error)
	StartGame(gameId string, requesterId string) (models.Game, error)
	CancelGame(gameId string, requesterId string) (models.Game, error)
	CreateWsTicket(userId string) models.WsTicket
	WsTickets() []models.WsTicket
	DeleteExpiredWsTickets() int
	ValidateWsTicket(ticketCode string) (*models.WsTicket, bool)
	// Cancels in-progress games. Used on shutdown because currently the session and games are corrupted on server shutdown / restart.
	CancelInProgressGames() int
	GetGamesByCreator(creatorId string) []models.Game
	GetGamesByUser(userId string) []models.Game
	Setup() error
}

// to be able to write it to disk
type serializableDatabase struct {
	Users     map[string]models.User
	Games     map[string]models.Game
	Tickets   map[string]models.WsTicket
	CreatedAt time.Time
}

type MemDatabase struct {
	ctx       context.Context
	clock     clock.Clock
	mu        sync.RWMutex
	users     map[string]models.User
	games     map[string]models.Game
	tickets   map[string]models.WsTicket
	createdAt time.Time
}

func (d *MemDatabase) WriteToDisk() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	dbPath := config.GetEnv().DbPath

	file, err := os.Create(dbPath)
	if err != nil {
		return err
	}
	defer file.Close()

	encoder := gob.NewEncoder(file)
	err = encoder.Encode(serializableDatabase{Users: d.users, Games: d.games, Tickets: d.tickets})
	if err != nil {
		return err
	}
	fmt.Println("DB successfully saved to ", dbPath)
	return nil
}

func (d *MemDatabase) LoadFromDisk(path ...string) error {
	d.mu.Lock()
	defer d.mu.Unlock()

	dbPath := config.GetEnv().DbPath

	if len(path) > 0 {
		dbPath = path[0]
	}

	file, err := os.Open(dbPath)
	if err != nil {
		return err
	}
	defer file.Close()

	decoder := gob.NewDecoder(file)
	serDb := serializableDatabase{}
	err = decoder.Decode(&serDb)
	if err != nil {
		return err
	}

	d.createdAt = serDb.CreatedAt
	d.games = serDb.Games
	d.tickets = serDb.Tickets
	d.users = serDb.Users
	if migrated := d.migrateLegacyLogins(); migrated > 0 {
		log.Printf("Migrated %d account(s) from email logins to usernames", migrated)
	}

	return nil
}

var (
	ErrUserExists              = errors.New("user already exists")
	ErrInvalidConnectionTicket = errors.New("invalid connection ticket")
	ErrGameNotFound            = errors.New("game not found")
	ErrSeatUnavailable         = errors.New("seat unavailable")
	ErrGameNotReady            = errors.New("game not ready")
	ErrGameNotRunning          = errors.New("game not running")
	ErrForbiddenAction         = errors.New("forbidden action")
	ErrNotYourTurn             = errors.New("not your turn")
	ErrNotAITurn               = errors.New("not AI turn")
	ErrIllegalAction           = errors.New("illegal action")
	ErrInvalidSeat             = errors.New("invalid seat")
	ErrInvalidTeam             = errors.New("invalid team")
	ErrSeatTeamMismatch        = errors.New("seat does not belong to team")
	ErrAlreadyInGame           = errors.New("player already in game")
	ErrLoadDbFromDisk          = errors.New("could not load DB from disk")
	ErrWriteDbToDisk           = errors.New("could not write DB into disk")
	ErrNotFound                = errors.New("record not found")
)

func NewMemDatabase(ctx context.Context, clock clock.Clock) Database {
	return &MemDatabase{
		ctx:       ctx,
		clock:     clock,
		createdAt: clock.Now().UTC(),
		users:     make(map[string]models.User),
		games:     make(map[string]models.Game),
		tickets:   make(map[string]models.WsTicket),
	}
}

func (d *MemDatabase) Setup() error {
	err := d.LoadFromDisk()

	if err != nil {
		log.Printf("Failed to load DB file from disk: %v", err)
		return err
	} else {
		log.Println("Loaded DB from disk")
	}

	return nil
}

func normalizeLogin(login string) string {
	return strings.ToLower(strings.TrimSpace(login))
}

// Usernames are how people sign in AND what other players see, so they are validated rather
// than sanitised: 3-20 characters, starting with a letter or a digit, then letters, digits,
// dots, underscores or dashes. Anything else would show up as an unreadable seat label.
var usernamePattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{2,19}$`)

// UsernameProblem returns a human-readable reason `name` cannot be used, or "" when it is fine.
func UsernameProblem(name string) string {
	trimmed := strings.TrimSpace(name)
	if trimmed == "" {
		return "Username is required"
	}
	if !usernamePattern.MatchString(trimmed) {
		return "Username must be 3-20 characters: letters, digits, dots, underscores or dashes, starting with a letter or a digit"
	}
	return ""
}

func normalizeGameId(gameId string) string {
	return strings.ToUpper(strings.TrimSpace(gameId))
}

func teamAllowsSeat(team int, seat int) bool {
	switch team {
	case 1:
		return seat == 1 || seat == 3
	case 2:
		return seat == 2 || seat == 4
	default:
		return false
	}
}

func validatePlayerPlacement(player models.HumanPlayer) error {
	if player.Index < 1 || player.Index > 4 {
		return ErrInvalidSeat
	}
	if player.Team != 1 && player.Team != 2 {
		return ErrInvalidTeam
	}
	if !teamAllowsSeat(player.Team, player.Index) {
		return ErrSeatTeamMismatch
	}

	return nil
}

func (db *MemDatabase) AddUser(user models.User) error {
	db.mu.Lock()
	defer db.mu.Unlock()

	for _, existing := range db.users {
		if normalizeLogin(existing.Username) == normalizeLogin(user.Username) {
			return ErrUserExists
		}
	}

	db.users[user.Id] = user
	return nil
}

func (db *MemDatabase) FindUserByUsername(username string) (models.User, bool) {
	db.mu.RLock()
	defer db.mu.RUnlock()

	for _, user := range db.users {
		if normalizeLogin(user.Username) == normalizeLogin(username) {
			return user, true
		}
	}

	return models.User{}, false
}

// migrateLegacyLogins upgrades accounts created while email was the login field: their
// username is the address they signed in with, so that is what they keep signing in with (and
// what they are shown as) instead of being locked out. The legacy field is then cleared.
// Called on load; a no-op on databases written since.
func (db *MemDatabase) migrateLegacyLogins() int {
	migrated := 0
	for id, user := range db.users {
		if normalizeLogin(user.Username) != "" || normalizeLogin(user.Email) == "" {
			continue
		}
		user.Username = strings.TrimSpace(user.Email)
		user.Email = ""
		db.users[id] = user
		migrated++
	}
	return migrated
}

func (db *MemDatabase) GetUser(userId string) (models.User, bool) {
	db.mu.RLock()
	defer db.mu.RUnlock()

	user, ok := db.users[userId]
	return user, ok
}

func (db *MemDatabase) Users() []models.User {
	db.mu.RLock()
	defer db.mu.RUnlock()

	users := make([]models.User, 0, len(db.users))
	for _, u := range db.users {
		users = append(users, u)
	}

	return users
}

func (db *MemDatabase) GetGame(gameId string) (models.Game, bool) {
	db.mu.RLock()
	defer db.mu.RUnlock()

	game, ok := db.games[normalizeGameId(gameId)]
	return game, ok
}

func (db *MemDatabase) Games() []models.Game {
	db.mu.RLock()
	defer db.mu.RUnlock()

	games := make([]models.Game, 0, len(db.games))
	for _, g := range db.games {
		games = append(games, g)
	}

	return games
}

func (db *MemDatabase) uniqueGameId() (string, error) {
	const alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

	for attempts := 0; attempts < 64; attempts++ {
		var builder strings.Builder
		builder.Grow(4)

		for i := 0; i < 4; i++ {
			n, err := rand.Int(rand.Reader, big.NewInt(int64(len(alphabet))))
			if err != nil {
				return "", err
			}
			builder.WriteByte(alphabet[n.Int64()])
		}

		id := builder.String()
		if _, exists := db.games[id]; !exists {
			return id, nil
		}
	}

	return "", fmt.Errorf("could not generate unique game id")
}

func (db *MemDatabase) CreateGame(creatorId string, player models.HumanPlayer) (models.Game, error) {
	if err := validatePlayerPlacement(player); err != nil {
		return models.Game{}, err
	}

	db.mu.Lock()
	defer db.mu.Unlock()

	id, err := db.uniqueGameId()
	if err != nil {
		return models.Game{}, err
	}

	player.JoinedAt = db.clock.Now().UTC().Format(time.RFC3339)
	game := models.Game{
		Id:           id,
		HumanPlayers: []models.HumanPlayer{player},
		TimeSteps:    0,
		Cards:        [][]int{},
		CreatedBy:    creatorId,
		CreatedAt:    db.clock.Now().UTC().Format(time.RFC3339),
		Status:       "lobby",
	}

	db.games[id] = game
	return game, nil
}

func (db *MemDatabase) UpdateGame(gameId string, game models.Game) error {
	db.mu.Lock()
	defer db.mu.Unlock()

	if _, found := db.games[gameId]; !found {
		return ErrNotFound
	}

	db.games[gameId] = game
	return nil
}

func (db *MemDatabase) JoinGame(gameId string, player models.HumanPlayer) (models.Game, error) {
	if err := validatePlayerPlacement(player); err != nil {
		return models.Game{}, err
	}

	db.mu.Lock()
	defer db.mu.Unlock()

	gameId = normalizeGameId(gameId)
	game, ok := db.games[gameId]

	if !ok {
		return models.Game{}, ErrGameNotFound
	}

	if game.Status == "running" {
		return models.Game{}, ErrGameNotReady
	}

	for _, existing := range game.HumanPlayers {
		if existing.UserId == player.UserId {
			return models.Game{}, ErrAlreadyInGame
		}
		if existing.Index == player.Index {
			return models.Game{}, ErrSeatUnavailable
		}
	}

	player.JoinedAt = db.clock.Now().UTC().Format(time.RFC3339)
	game.HumanPlayers = append(game.HumanPlayers, player)
	db.games[gameId] = game
	return game, nil
}

func (db *MemDatabase) StartGame(gameId string, requesterId string) (models.Game, error) {
	db.mu.Lock()
	defer db.mu.Unlock()

	gameId = normalizeGameId(gameId)
	game, ok := db.games[gameId]
	if !ok {
		return models.Game{}, ErrGameNotFound
	}
	if game.CreatedBy != requesterId {
		return models.Game{}, ErrForbiddenAction
	}

	if game.Status == "running" {
		return models.Game{}, ErrGameNotReady
	}

	if len(game.HumanPlayers) == 0 || len(game.HumanPlayers) > 4 {
		return models.Game{}, ErrGameNotReady
	}

	game.Status = "running"
	game.StartedAt = db.clock.Now().UTC().Format(time.RFC3339)
	db.games[gameId] = game
	return game, nil
}

func (db *MemDatabase) CancelGame(gameId string, requesterId string) (models.Game, error) {
	db.mu.Lock()
	defer db.mu.Unlock()

	gameId = normalizeGameId(gameId)
	game, ok := db.games[gameId]
	if !ok {
		return models.Game{}, ErrGameNotFound
	}
	if game.CreatedBy != requesterId {
		return models.Game{}, ErrForbiddenAction
	}

	delete(db.games, gameId)

	game.Status = "canceled"
	return game, nil
}

func (db *MemDatabase) CreateWsTicket(userId string) models.WsTicket {
	// Long enough to survive a slow handshake, short enough that a leaked URL is not a
	// credential. The client asks for a FRESH ticket on every reconnect attempt, so this window
	// only has to cover "fetch ticket, open the socket" — which on a mobile network can take
	// seconds, and an expired ticket fails the upgrade with a bare 401 the browser reports as a
	// generic connection failure.
	const secondsToLive = 60
	code := getUid()
	expiresAt := db.clock.Now().UTC().Add(time.Second * secondsToLive)
	ticket := models.WsTicket{Code: code, ExpiresAtUTC: expiresAt, UserId: userId}

	db.mu.Lock()
	db.tickets[code] = ticket
	db.mu.Unlock()

	return ticket
}

func (db *MemDatabase) WsTickets() []models.WsTicket {
	db.mu.RLock()
	defer db.mu.RUnlock()

	tickets := make([]models.WsTicket, 0, len(db.tickets))
	for _, t := range db.tickets {
		tickets = append(tickets, t)
	}

	return tickets
}

func (db *MemDatabase) DeleteExpiredWsTickets() int {
	count := 0
	currentTime := db.clock.Now().UTC()
	for _, ticket := range db.tickets {
		if ticket.ExpiresAtUTC.Before(currentTime) {
			db.mu.Lock()
			delete(db.tickets, ticket.Code)
			db.mu.Unlock()
			count++
		}
	}

	return count
}

func (db *MemDatabase) ValidateWsTicket(ticketCode string) (*models.WsTicket, bool) {
	db.mu.RLock()
	ticket, ok := db.tickets[ticketCode]
	db.mu.RUnlock()

	if !ok {
		log.Println("ticket not found")
		return nil, false
	}

	currentTime := db.clock.Now().UTC()
	valid := currentTime.Before(ticket.ExpiresAtUTC)
	return &ticket, valid
}

// Cancels in-progress games. Used on shutdown because currently the session and games are corrupted on server shutdown / restart.
func (db *MemDatabase) CancelInProgressGames() int {
	db.mu.Lock()
	defer db.mu.Unlock()

	count := 0
	for gameId, game := range db.games {
		if game.Status == "running" {
			game.Status = "canceled"
			db.games[gameId] = game
			count++
		}
	}

	return count
}

func (db *MemDatabase) GetGamesByCreator(creatorId string) []models.Game {
	db.mu.RLock()
	defer db.mu.RUnlock()

	var games []models.Game
	for _, game := range db.games {
		if game.CreatedBy == creatorId {
			games = append(games, game)
		}
	}
	return games
}

func (db *MemDatabase) GetGamesByUser(userId string) []models.Game {
	db.mu.RLock()
	defer db.mu.RUnlock()

	seen := make(map[string]struct{})
	var games []models.Game

	for _, game := range db.games {
		if _, exists := seen[game.Id]; exists {
			continue
		}

		// User created the game OR user is a player in the game
		isCreator := game.CreatedBy == userId
		isPlayer := false
		for _, player := range game.HumanPlayers {
			if player.UserId == userId {
				isPlayer = true
				break
			}
		}

		if isCreator || isPlayer {
			seen[game.Id] = struct{}{}
			games = append(games, game)
		}
	}
	return games
}
