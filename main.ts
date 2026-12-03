// Nonogram solver in two stages. First, exact line propagation: for every
// row and column a forward/backward DP over block placements settles the
// cells all placements agree on. Whatever stays open is finished by
// probing (every unknown cell tried both ways; a value that contradicts
// is ruled out, and the cells both trials agree on are forced) and a
// depth-first search that probes at every node. The search budget is
// counted in probing trials, never in wall time, so two runs of the same
// input always produce the same output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

// ---------------------------------------------------------------------------
// Line propagation
// ---------------------------------------------------------------------------

// Solve one line exactly. F[j][i]: the first j blocks fit in the first i
// cells, ending on a clean boundary (cell i-1 empty, or i = 0). A[j][i]: the
// blocks from j on fit in the suffix starting at the clean boundary i.
// A cell is forced filled when some feasible block placement covers it and
// no feasible arrangement leaves it empty, and forced empty the other way.
function solveLine(line: Int8Array, clue: number[], out: Int8Array, F: Uint8Array, A: Uint8Array, pre: Int32Array, diff: Int32Array): boolean {
  const n = line.length;
  const k = clue.length;
  const W = n + 1;
  pre[0] = 0;
  for (let i = 0; i < n; i++) pre[i + 1] = pre[i]! + (line[i] === EMPTY ? 1 : 0);
  const noEmpty = (a: number, b: number) => pre[b]! - pre[a]! === 0;
  F.fill(0, 0, (k + 1) * W);
  A.fill(0, 0, (k + 1) * W);
  F[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (F[j * W + i] !== 1) continue;
      if (i < n && line[i] !== FILLED) F[j * W + i + 1] = 1;
      if (j < k) {
        const e = i + clue[j]!;
        if (e <= n && noEmpty(i, e)) {
          if (e === n) F[(j + 1) * W + n] = 1;
          else if (line[e] !== FILLED) F[(j + 1) * W + e + 1] = 1;
        }
      }
    }
  }
  if (F[k * W + n] !== 1) return false;
  A[k * W + n] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let ok = 0;
      if (i < n && line[i] !== FILLED && A[j * W + i + 1] === 1) ok = 1;
      if (ok === 0 && j < k) {
        const e = i + clue[j]!;
        if (e <= n && noEmpty(i, e)) {
          if (e === n) {
            if (j + 1 === k) ok = 1;
          } else if (line[e] !== FILLED && A[(j + 1) * W + e + 1] === 1) ok = 1;
        }
      }
      if (ok === 1) A[j * W + i] = 1;
    }
  }
  diff.fill(0, 0, n + 1);
  for (let t = 0; t < n; t++) out[t] = UNKNOWN;
  // During the placement pass, out[e] = EMPTY marks cell e as the separator
  // right after a feasible placement: it is empty in that arrangement. The
  // final pass reads each cell's marker before overwriting it.
  for (let j = 0; j < k; j++) {
    const L = clue[j]!;
    for (let s = 0; s + L <= n; s++) {
      if (F[j * W + s] !== 1) continue;
      const e = s + L;
      if (!noEmpty(s, e)) continue;
      const right = e === n ? j + 1 === k : line[e] !== FILLED && A[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      diff[s] = diff[s]! + 1;
      diff[e] = diff[e]! - 1;
      if (e < n) out[e] = EMPTY;
    }
  }
  let cover = 0;
  for (let t = 0; t < n; t++) {
    cover += diff[t]!;
    const canFill = cover > 0;
    let canEmpty = out[t] === EMPTY;
    if (!canEmpty && line[t] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (F[j * W + t] === 1 && A[j * W + t + 1] === 1) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return false;
    out[t] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

interface Scratch {
  line: Int8Array;
  out: Int8Array;
  F: Uint8Array;
  A: Uint8Array;
  pre: Int32Array;
  diff: Int32Array;
}

function makeScratch(maxLen: number, maxBlocks: number): Scratch {
  return {
    line: new Int8Array(maxLen),
    out: new Int8Array(maxLen),
    F: new Uint8Array((maxBlocks + 1) * (maxLen + 1)),
    A: new Uint8Array((maxBlocks + 1) * (maxLen + 1)),
    pre: new Int32Array(maxLen + 1),
    diff: new Int32Array(maxLen + 1),
  };
}

// Propagate line solutions to a fixed point, in place. Only the lines in
// rowDirty / colDirty are solved first; a line is re-solved when a cell in
// it changes. Returns 'solved' | 'stuck' | 'contradiction'.
function propagate(p: Puzzle, grid: Int8Array, sc: Scratch, rowDirty: Uint8Array, colDirty: Uint8Array): string {
  const { w, h } = p;
  let anyDirty = true;
  while (anyDirty) {
    anyDirty = false;
    for (let y = 0; y < h; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < w; x++) sc.line[x] = grid[y * w + x]!;
      if (!solveLine(sc.line.subarray(0, w), p.rows[y]!, sc.out, sc.F, sc.A, sc.pre, sc.diff)) return 'contradiction';
      for (let x = 0; x < w; x++) {
        const v = sc.out[x]!;
        if (v !== UNKNOWN && grid[y * w + x] === UNKNOWN) {
          grid[y * w + x] = v;
          colDirty[x] = 1;
          anyDirty = true;
        }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < h; y++) sc.line[y] = grid[y * w + x]!;
      if (!solveLine(sc.line.subarray(0, h), p.cols[x]!, sc.out, sc.F, sc.A, sc.pre, sc.diff)) return 'contradiction';
      for (let y = 0; y < h; y++) {
        const v = sc.out[y]!;
        if (v !== UNKNOWN && grid[y * w + x] === UNKNOWN) {
          grid[y * w + x] = v;
          rowDirty[y] = 1;
          anyDirty = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// ---------------------------------------------------------------------------
// Probing and search
// ---------------------------------------------------------------------------

function allDirty(p: Puzzle): { rows: Uint8Array; cols: Uint8Array } {
  return { rows: new Uint8Array(p.h).fill(1), cols: new Uint8Array(p.w).fill(1) };
}

function cellDirty(p: Puzzle, cell: number): { rows: Uint8Array; cols: Uint8Array } {
  const rows = new Uint8Array(p.h);
  const cols = new Uint8Array(p.w);
  rows[Math.floor(cell / p.w)] = 1;
  cols[cell % p.w] = 1;
  return { rows, cols };
}

// Probing, in place. The grid enters at a fixed point outside the given
// dirty lines and leaves at a full fixed point. Each unknown cell is tried
// both ways on a copy: a value whose trial contradicts is ruled out and the
// other trial's grid is adopted wholesale; when neither contradicts, the
// cells both trials agree on are forced. Passes repeat until one pass moves
// nothing. Returns 'solved' | 'stuck' | 'contradiction'.
function probe(p: Puzzle, grid: Int8Array, sc: Scratch, budget: { trials: number }, rows: Uint8Array, cols: Uint8Array): string {
  let status = propagate(p, grid, sc, rows, cols);
  if (status !== 'stuck') return status;
  let moved = true;
  while (moved && budget.trials > 0) {
    moved = false;
    for (let cell = 0; cell < grid.length && budget.trials > 0; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const trialA = grid.slice();
      trialA[cell] = FILLED;
      const dA = cellDirty(p, cell);
      budget.trials--;
      const statusA = propagate(p, trialA, sc, dA.rows, dA.cols);
      if (statusA === 'solved') {
        grid.set(trialA);
        return 'solved';
      }
      if (budget.trials <= 0) {
        // Out of budget mid-cell: a contradiction still settles the cell.
        if (statusA === 'contradiction') {
          grid[cell] = EMPTY;
          const dE = cellDirty(p, cell);
          return propagate(p, grid, sc, dE.rows, dE.cols);
        }
        const d = allDirty(p);
        return propagate(p, grid, sc, d.rows, d.cols);
      }
      const trialB = grid.slice();
      trialB[cell] = EMPTY;
      const dB = cellDirty(p, cell);
      budget.trials--;
      const statusB = propagate(p, trialB, sc, dB.rows, dB.cols);
      if (statusB === 'solved' && statusA === 'contradiction') {
        grid.set(trialB);
        return 'solved';
      }
      if (statusA === 'contradiction' && statusB === 'contradiction') return 'contradiction';
      let changed = false;
      if (statusA === 'contradiction') {
        grid.set(trialB);
        changed = true;
      } else if (statusB === 'contradiction') {
        grid.set(trialA);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
            grid[i] = trialA[i]!;
            changed = true;
          }
        }
        if (changed) {
          const d = allDirty(p);
          const r = propagate(p, grid, sc, d.rows, d.cols);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  const d = allDirty(p);
  return propagate(p, grid, sc, d.rows, d.cols);
}

// The branching cell: the first unknown cell of the row or column with the
// fewest unknown cells, or -1 when the grid is full.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { w, h } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < w; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

function searchCells(p: Puzzle, grid: Int8Array, sc: Scratch, budget: { trials: number }): Int8Array | null {
  // grid is at a fixed point on entry.
  const d = allDirty(p);
  const status = probe(p, grid, sc, budget, d.rows, d.cols);
  if (status === 'solved') return grid;
  if (status === 'contradiction' || budget.trials <= 0) return null;
  const cell = branchCell(p, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    if (budget.trials <= 0) return null;
    const trial = grid.slice();
    trial[cell] = v;
    const cd = cellDirty(p, cell);
    const r = propagate(p, trial, sc, cd.rows, cd.cols);
    if (r === 'solved') return trial;
    if (r === 'contradiction') continue;
    const found = searchCells(p, trial, sc, budget);
    if (found) return found;
  }
  return null;
}


// ---------------------------------------------------------------------------

function solvePuzzle(p: Puzzle): Int8Array {
  let maxBlocks = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxBlocks) maxBlocks = c.length;
  const sc = makeScratch(Math.max(p.w, p.h), maxBlocks);
  const grid = new Int8Array(p.w * p.h);
  const rowDirty = new Uint8Array(p.h).fill(1);
  const colDirty = new Uint8Array(p.w).fill(1);
  const first = propagate(p, grid, sc, rowDirty, colDirty);
  if (first === 'solved') return grid;
  if (first === 'stuck') {
    // Deterministic trial budget by puzzle area: the small and medium
    // tiers are the ones a probing search can realistically finish, and
    // the caps keep the whole set well inside the wall limit even when
    // every budget is exhausted.
    const area = p.w * p.h;
    const cap = area <= 900 ? 30000 : area <= 2500 ? 60000 : 45000;
    const budget = { trials: cap };
    const found = searchCells(p, grid, sc, budget);
    if (found) return found;
  }
  const partial = new Int8Array(p.w * p.h);
  const rd = new Uint8Array(p.h).fill(1);
  const cd = new Uint8Array(p.w).fill(1);
  propagate(p, partial, sc, rd, cd);
  return partial;
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (s: string): number[] => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w, h, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, p: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
// Small puzzles first so their answers are banked early; the order is fixed
// by (area, id), which keeps the run deterministic.
puzzles.sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h || (a.id < b.id ? -1 : 1));
for (const { id, p } of puzzles) {
  const grid = solvePuzzle(p);
  const outLines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FILLED ? '#' : '.';
    outLines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), outLines.join('\n') + '\n');
}
