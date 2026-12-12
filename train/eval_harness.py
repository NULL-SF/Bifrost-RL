"""Measure game clocks and validate moves with the official Tablut rules.
Support Stage 1 and Stage 3 selection and Stage 4 export audits."""
import copy
import time
import math
import random
import importlib.util
import sys
import uuid
from pathlib import Path
if "__file__" in globals():
    HERE = Path(__file__).resolve().parent
    TABLUT_DIR = next((p for p in (HERE, HERE.parent, HERE.parent.parent)
                       if (p / "Tablut.py").is_file()), None)
    if TABLUT_DIR is None:
        raise FileNotFoundError("Place official Tablut.py beside train/ or in its parent directory")
    sys.path.insert(0, str(TABLUT_DIR))
    sys.path.insert(0, str(HERE))
import Tablut


# --- Track elapsed time and move faults independently of the wrapped player ---
class StrictAuditPlayer:
    # --- Initialize buffers and configuration ---
    def __init__(self, player, budget=60.0, label="player"):
        self.player = player
        self.budget = float(budget)
        if not math.isfinite(self.budget) or self.budget <= 0:
            raise ValueError("Budget must be finite and positive")
        self.label = label
        self.elapsed = 0.0
        self.moves = []
        self.faults = []

    # --- Forward attribute access to the wrapped player ---
    def __getattr__(self, name):
        return getattr(self.player, name)

    # --- Time a move request and validate the returned move ---
    def _call(self, board, attacker):
        original = copy.deepcopy(board)
        method = self.player.play_attacker if attacker else self.player.play_defender
        start = time.perf_counter()
        error = None
        move = None
        try:
            move = method(board)
        except BaseException as exc:
            error = exc
        dt = time.perf_counter() - start
        self.elapsed += dt
        self.moves.append(dict(attacker=attacker, seconds=dt, total_seconds=self.elapsed))
        if error is not None:
            self.faults.append(f"move {len(self.moves)} exception {type(error).__name__}: {error}")
        if self.elapsed > self.budget:
            self.faults.append(f"external clock overrun at move {len(self.moves)}: {self.elapsed:.6f}s > {self.budget:.6f}s")
        if error is None:
            # Official rules are the oracle; no engine-generated legality list.
            probe = Tablut.Tablut.__new__(Tablut.Tablut)
            probe.board = original
            probe.rounds_played = 0
            try:
                legal = probe.make_move(attacker, move)
            except Exception as exc:
                legal = False
                self.faults.append(f"malformed move {move!r}: {exc}")
            if not legal:
                self.faults.append(f"illegal move {len(self.moves)}: {move!r}")
        self.verify()
        return move

    # --- Choose a move for the attacking side ---
    def play_attacker(self, board):
        return self._call(board, True)

    # --- Choose a move for the defending side ---
    def play_defender(self, board):
        return self._call(board, False)

    # --- Raise an error if the player exceeded its budget or made an invalid move ---
    def verify(self):
        # Tablut.play catches our exception as well: every caller must also
        # verify after play returns, so a swallowed exception cannot pass.
        if self.faults:
            raise RuntimeError(f"Strict audit {self.label} FAILED: " + "; ".join(self.faults))

    # --- Return recorded timing and move-validation results ---
    def report(self):
        self.verify()
        return dict(label=self.label, tested_moves=len(self.moves), seconds=self.elapsed,
                    budget=self.budget, exceptions=0, illegal_moves=0, overruns=0)


def audit_continuation_game(game, attacker, defender, budget=60.0, max_plies=None):
    """Play with the official rules and strict clocks; production has no ply cap."""
    a = StrictAuditPlayer(attacker, budget, "attacker")
    d = StrictAuditPlayer(defender, budget, "defender")
    plies = 0
    while max_plies is None or plies < max_plies:
        is_a = plies % 2 == 0
        player = a if is_a else d
        move = (player.play_attacker if is_a else player.play_defender)(copy.deepcopy(game.board))
        if not game.make_move(is_a, move):
            raise RuntimeError(f"Illegal audited move: {move!r}")
        plies += 1
        if game.check_if_game_over(not is_a):
            a.report()
            d.report()
            return a, d, plies
    raise RuntimeError(f"Official audit did not finish within {max_plies} plies")


# --- Play a benchmark game from the supplied opening and audit both players ---
def _benchmark_game(candidate, opponent, c_att, opening=(), budget=60.0, max_plies=None):
    reset_player(candidate, c_att)
    reset_player(opponent, not c_att)
    candidate.remaining_budget = opponent.remaining_budget = budget - (1.5 if opening else 0.0)
    game = Tablut.Tablut()
    game.past_positions = [game.compute_zobrist_hash(True)]
    for ply, encoded in enumerate(opening):
        f, t = divmod(int(encoded), 81)
        if not game.make_move(ply % 2 == 0, [[f // 9, f % 9], [t // 9, t % 9]]):
            raise RuntimeError(f"Illegal benchmark opening: {encoded}")
        game.past_positions.append(game.compute_zobrist_hash(ply % 2 != 0))
    for player, role in ((candidate, c_att), (opponent, not c_att)):
        player.game_history = [int(h) for h in game.past_positions]
        player.last_role = role
        player.last_post_board = None
    a, d, plies = audit_continuation_game(
        game, candidate if c_att else opponent, opponent if c_att else candidate,
        budget=budget, max_plies=max_plies)
    score = 0.5 if game.winner is None else float(game.winner == ("A" if c_att else "D"))
    return dict(score=score, winner=game.winner, finished=True, plies=plies,
                t_att=a.elapsed, t_def=d.elapsed, candidate_seconds=a.elapsed if c_att else d.elapsed,
                opponent_seconds=d.elapsed if c_att else a.elapsed)


# --- Run paired full-clock games with exclusive access to the GPU ---
def run_exclusive_fc_match(label, p_cand, p_opp, n_pairs=8, seed=197000,
                           budget_s=60.0, max_plies=None, start_mode="paired_2ply"):
    if n_pairs < 1 or not math.isfinite(budget_s) or budget_s <= 0:
        raise ValueError("Positive pair count and finite positive budget required")
    if start_mode not in ("standard_init", "paired_2ply"):
        raise ValueError("Unknown opening mode")
    openings = [()] * n_pairs if start_mode == "standard_init" else generate_openings(n_pairs, seed)
    games = [_benchmark_game(p_cand, p_opp, role, opening, budget_s, max_plies)
             for opening in openings
             for role in (True, False)]
    if not games:
        raise RuntimeError("Official benchmark tested zero games")
    result = dict(games=len(games), decided=len(games),
                  W=sum(g["score"] == 1 for g in games),
                  D=sum(g["score"] == 0.5 for g in games),
                  L=sum(g["score"] == 0 for g in games), Tr=0,
                  pct=100.0 * sum(g["score"] for g in games) / len(games),
                  peak_c=max(g["candidate_seconds"] for g in games),
                  peak_o=max(g["opponent_seconds"] for g in games),
                  faults_c=0, faults_o=0, overruns=0, match_reports=games)
    print(f"[STRICT OFFICIAL {label}] {result}", flush=True)
    return result



# --- Reset per-game player state for the requested side ---
def reset_player(player, role):
    player._reset_game_state(role)
    if getattr(player, "_audit_force_cpu", False) and player.use_gpu:
        raise RuntimeError("Forced CPU player activated GPU after game reset")
    if getattr(player, "_audit_require_gpu", False) and not player.use_gpu:
        raise RuntimeError("Requested GPU inactive after game reset")


def load_standalone(path, require_gpu=None, force_cpu=False):
    """Fresh source and unique namespace, independent even for identical filenames."""
    path = Path(path).resolve()
    if path.suffix != ".py" or not path.is_file():
        raise ValueError(f"Expected standalone Python file: {path}")
    name = "_standalone_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        player = module.Player(force_cpu=True) if force_cpu else module.Player()
        player._audit_force_cpu = bool(force_cpu)
        player._audit_require_gpu = bool(getattr(player, "use_gpu", False)) if require_gpu is None else bool(require_gpu)
        reset_player(player, True)
        return module, player
    except BaseException:
        sys.modules.pop(name, None)
        raise


def generate_openings(n_pairs=50, seed=7777):
    """Deterministic legal two-ply openings using only the official rules."""
    rng = random.Random(seed)
    # --- Enumerate moves accepted by the official game rules ---
    def legal_moves(game, role):
        moves = []
        for fr in range(81):
            piece = game.board[fr // 9][fr % 9]
            if piece not in (("A",) if role else ("D", "K")):
                continue
            for to in range(81):
                if fr // 9 != to // 9 and fr % 9 != to % 9:
                    continue
                probe = copy.deepcopy(game)
                move = [[fr // 9, fr % 9], [to // 9, to % 9]]
                if probe.make_move(role, move):
                    moves.append((fr * 81 + to, move))
        return moves
    openings = []; seen = set()
    for _ in range(max(256, n_pairs * 256)):
        if len(openings) == n_pairs:
            return openings
        game = Tablut.Tablut()
        game.past_positions = [game.compute_zobrist_hash(True)]
        opening = []
        for role in (True, False):
            moves = legal_moves(game, role)
            if not moves:
                break
            encoded, move = rng.choice(moves)
            game.make_move(role, move)
            if game.check_if_game_over(not role):
                break
            opening.append(encoded)
        key = tuple(opening)
        if len(key) == 2 and key not in seen:
            seen.add(key); openings.append(key)
    raise RuntimeError("Cannot generate requested unique nonterminal two-ply openings")
