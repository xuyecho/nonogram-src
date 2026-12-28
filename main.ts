// Nonogram solver — original implementation by Micky for @zyanmicky.
// Line solving (exact per-line DP) + propagation to a fixed point +
// depth-first search with branching on the most constrained line.
// Deterministic: no clock, no randomness; work is bounded by a
// node/line-solve budget, never by wall time.
import { readFileSync, readdirSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---- total work budget (line-DP cell visits) for the whole set ----
// Calibrated so a practice run stays well under a third of the 60 s wall.
const TOTAL_WORK = 600000000;

// Probing depth: probe at DFS nodes with depth < PROBE_DEPTH (pass 2),
// but only while the grid still has few unknowns (probing is wasted work
// on the near-blank 60-70 puzzles, where it moves almost nothing).
const PROBE_DEPTH = 2;
const PROBE_UNKNOWN_MAX = 2000;
// Max full probing passes at one node.
const PROBE_PASSES = 4;

// ---------------- puzzle parsing ----------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

function cluesMatch(cells, clue) {
  const got = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { got.push(run); run = 0; }
  }
  if (run > 0) got.push(run);
  if (got.length !== clue.length) return false;
  for (let i = 0; i < got.length; i++) if (got[i] !== clue[i]) return false;
  return true;
}

function verifyGrid(p, grid) {
  const { w: W, h: H, rows, cols } = p;
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!cluesMatch(line.subarray(0, W), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!cluesMatch(line.subarray(0, H), cols[x])) return false;
  }
  return true;
}

// ---------------- solver for one puzzle ----------------
function makeSolver(p) {
  const { w: W, h: H, rows, cols } = p;
  const N = W * H;
  const maxL = Math.max(W, H);
  // DP buffers, reused across every line solve.
  const maxK = 64;
  const fwd = new Uint8Array((maxK + 1) * (maxL + 2));
  const bwd = new Uint8Array((maxK + 1) * (maxL + 2));
  const emptyPref = new Int32Array(maxL + 1);
  const fillPref = new Int32Array(maxL + 1);
  const canEmpty = new Uint8Array(maxL);
  const fillDiff = new Int32Array(maxL + 1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const lineTmp = new Int8Array(maxL);

  let work = 0;
  let limit = Infinity;

  // Exact line solve: writes the forced cells of `line` (length L, clue)
  // into `out`. Returns false on contradiction.
  function solveLine(line, L, clue, out) {
    const k = clue.length;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const S = L + 1; // fwd stride
    const T = L + 2; // bwd stride
    work += (k + 1) * (L + 1) * 2;
    // fwd[j][i]: blocks 0..j-1 fit inside [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = fillPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * S;
      const prev = (j - 1) * S;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
            if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * S + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit inside [i, L).
    for (let i = 0; i <= L + 1; i++) bwd[k * T + i] = 1;
    for (let i = 0; i <= L; i++) bwd[k * T + i] = (fillPref[L] - fillPref[i] === 0) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * T;
      const next = (j + 1) * T;
      bwd[base + L + 1] = 0;
      for (let i = L; i >= 0; i--) {
        let ok = 0;
        if (i < L && line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && emptyPref[e] - emptyPref[i] === 0) {
            if (j === k - 1) ok = bwd[k * T + e] === 1 ? 1 : 0;
            else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    // Which cells can be empty / filled.
    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let c = 0; c <= L; c++) fillDiff[c] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * S + c] === 1 && bwd[j * T + c + 1] === 1) { canEmpty[c] = 1; break; }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
        let left = 0;
        if (j === 0) left = fwd[s] === 1 ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[j * S + s - 1] === 1) left = 1;
        if (!left) continue;
        const e = s + len;
        let right = 0;
        if (j === k - 1) right = bwd[k * T + e] === 1 ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwd[(j + 1) * T + e + 1] === 1) right = 1;
        if (!right) continue;
        fillDiff[s]++;
        fillDiff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillDiff[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Propagate to a fixed point. rowDirty/colDirty are Uint8Arrays marking
  // the lines to (re)check first; they are consumed. Returns
  // 'solved' | 'stuck' | 'contradiction'. Stops early when work > limit.
  function propagate(grid, rowDirty, colDirty) {
    let changed = true;
    while (changed) {
      changed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x];
          if (rowBuf[x] === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (work > limit) return 'stuck';
        if (!solveLine(rowBuf, W, rows[y], rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x];
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x];
          if (colBuf[y] === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (work > limit) return 'stuck';
        if (!solveLine(colBuf, H, cols[x], colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y];
            rowDirty[y] = 1;
            changed = true;
          }
        }
      }
    }
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verifyGrid(p, grid) ? 'solved' : 'contradiction';
  }

  function allDirty() {
    const rd = new Uint8Array(H).fill(1);
    const cd = new Uint8Array(W).fill(1);
    return [rd, cd];
  }

  function singleDirty(cell) {
    const rd = new Uint8Array(H);
    const cd = new Uint8Array(W);
    rd[(cell / W) | 0] = 1;
    cd[cell % W] = 1;
    return [rd, cd];
  }

  // Probing: try every unknown cell both ways; a value that contradicts
  // is ruled out, cells both trials agree on are set. Repeats until a
  // full pass moves nothing. Returns 'solved' | 'stuck' | 'contradiction'.
  function probe(grid) {
    for (let pass = 0; pass < PROBE_PASSES; pass++) {
      let moved = false;
      for (let cell = 0; cell < N; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (work > limit) return 'stuck';
        const tF = grid.slice();
        tF[cell] = FILLED;
        const [rdF, cdF] = singleDirty(cell);
        const sF = propagate(tF, rdF, cdF);
        if (sF === 'solved') { grid.set(tF); return 'solved'; }
        const tE = grid.slice();
        tE[cell] = EMPTY;
        const [rdE, cdE] = singleDirty(cell);
        const sE = propagate(tE, rdE, cdE);
        if (sE === 'solved') { grid.set(tE); return 'solved'; }
        if (sF === 'contradiction' && sE === 'contradiction') return 'contradiction';
        if (sF === 'contradiction') {
          grid[cell] = EMPTY;
          const [rd, cd] = singleDirty(cell);
          const s = propagate(grid, rd, cd);
          if (s !== 'stuck') return s;
          moved = true;
        } else if (sE === 'contradiction') {
          grid[cell] = FILLED;
          const [rd, cd] = singleDirty(cell);
          const s = propagate(grid, rd, cd);
          if (s !== 'stuck') return s;
          moved = true;
        } else {
          let any = false;
          for (let i = 0; i < N; i++) {
            if (grid[i] === UNKNOWN && tF[i] !== UNKNOWN && tF[i] === tE[i]) {
              grid[i] = tF[i];
              any = true;
            }
          }
          if (any) {
            const [rd, cd] = allDirty();
            const s = propagate(grid, rd, cd);
            if (s !== 'stuck') return s;
            moved = true;
          }
        }
        if (work > limit) return 'stuck';
      }
      if (!moved) return 'stuck';
    }
    return 'stuck';
  }

  // Branch cell: first unknown cell of the row/column with the fewest
  // unknown cells (> 0). Deterministic.
  function branchCell(grid) {
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  function dfs(grid, depth, dirty) {
    if (work > limit) return null;
    // Incremental: the parent was at a fixed point, so only the lines
    // through the newly set cell can move first; the rest cascade.
    const [rd, cd] = dirty ?? allDirty();
    const st = propagate(grid, rd, cd);
    if (st === 'solved') return grid;
    if (st === 'contradiction') return null;
    if (depth < PROBE_DEPTH) {
      let unk = 0;
      for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) unk++;
      if (unk <= PROBE_UNKNOWN_MAX) {
        const pr = probe(grid);
        if (pr === 'solved') return grid;
        if (pr === 'contradiction') return null;
        if (work > limit) return null;
      }
    }
    const cell = branchCell(grid);
    if (cell < 0) return null;
    // Filled first: planted density is above 0.5, so filled is likelier.
    for (const v of [FILLED, EMPTY]) {
      const g2 = grid.slice();
      g2[cell] = v;
      const r = dfs(g2, depth + 1, singleDirty(cell));
      if (r) return r;
      if (work > limit) return null;
    }
    return null;
  }

  function solve(cap) {
    limit = cap;
    work = 0;
    const grid = new Int8Array(N);
    const r = dfs(grid, 0);
    if (r) return { grid: r, solved: true, work };
    // Partial grid (unknowns as empty) is still a valid-format answer.
    return { grid, solved: false, work };
  }

  return { solve, getWork: () => work };
}

// ---------------- driver: one run over the whole set ----------------
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(IN).sort();
const puzzles = ids.map((id) => ({
  id,
  p: parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')),
}));
// Smallest first: easy instances bank work for the big ones.
puzzles.sort((a, b) => (a.p.w * a.p.h) - (b.p.w * b.p.h));

let used = 0;
for (const { id, p } of puzzles) {
  // This instance may use up to half of the remaining budget. Small
  // instances use almost nothing, so the medium ones (which are winnable)
  // get a generous share; the biggest ones share what is left.
  const cap = Math.floor((TOTAL_WORK - used) / 2);
  const solver = makeSolver(p);
  const { grid, solved } = solver.solve(cap);
  used += solver.getWork();
  const out = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), out.join('\n') + '\n');
}
