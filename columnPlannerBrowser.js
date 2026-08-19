'use strict';

function dist(a,b){ return Math.hypot(a[0]-b[0], a[1]-b[1]); }
function parseWKT(wkt) {
    if (!wkt || typeof wkt !== 'string') return [];

    const rings = [];
    const re = /\(\(([^()]+)\)\)/g;
    let m;

    while ((m = re.exec(wkt)) !== null) {
        const coords = m[1].split(',').map(pair => {
            const parts = pair.trim().split(/\s+/).map(Number);
            return [parts[0], parts[1]];
        });

        rings.push(coords);
    }

    return rings;
}


/**
 * Calculate bounding box of a polygon.
 */
function bbox(points) {
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (const [x, y] of points) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
    }

    return {
        minX,
        minY,
        maxX,
        maxY,
        w: maxX - minX,
        h: maxY - minY,
        cx: (minX + maxX) / 2,
        cy: (minY + maxY) / 2
    };
}


/**
 * Point-in-polygon test.
 */
function pointInPolygon(pt, poly) {
    const x = pt[0];
    const y = pt[1];

    let inside = false;

    for (
        let i = 0, j = poly.length - 1;
        i < poly.length;
        j = i++
    ) {
        const xi = poly[i][0];
        const yi = poly[i][1];

        const xj = poly[j][0];
        const yj = poly[j][1];

        const intersect =
            ((yi > y) !== (yj > y)) &&
            (x < ((xj - xi) * (y - yi)) / (yj - yi) + xi);

        if (intersect) {
            inside = !inside;
        }
    }

    return inside;
}


/**
 * Decompose an orthogonal/rectilinear polygon into
 * simple axis-aligned rectangular pieces.
 *
 * The column algorithm only needs the resulting rectangles
 * as {x0, y0, x1, y1}.
 */
function decomposeRectilinear(poly) {

    if (!poly || poly.length < 4) {
        return [];
    }

    const xs = [...new Set(
        poly.map(p => p[0])
    )].sort((a, b) => a - b);

    const ys = [...new Set(
        poly.map(p => p[1])
    )].sort((a, b) => a - b);

    const rectangles = [];

    /*
     * Create small cells between every pair of X/Y coordinates.
     * A cell belongs to the polygon if its center is inside.
     */
    for (let xi = 0; xi < xs.length - 1; xi++) {

        const x0 = xs[xi];
        const x1 = xs[xi + 1];

        if (x1 <= x0) continue;

        for (let yi = 0; yi < ys.length - 1; yi++) {

            const y0 = ys[yi];
            const y1 = ys[yi + 1];

            if (y1 <= y0) continue;

            const cx = (x0 + x1) / 2;
            const cy = (y0 + y1) / 2;

            if (pointInPolygon([cx, cy], poly)) {
                rectangles.push({
                    x0,
                    y0,
                    x1,
                    y1
                });
            }
        }
    }

    /*
     * Merge horizontally adjacent rectangles.
     */
    let changed = true;

    while (changed) {

        changed = false;

        outer:
        for (let i = 0; i < rectangles.length; i++) {

            for (let j = i + 1; j < rectangles.length; j++) {

                const A = rectangles[i];
                const B = rectangles[j];

                // Same Y range, touching horizontally
                if (
                    Math.abs(A.y0 - B.y0) < 1e-9 &&
                    Math.abs(A.y1 - B.y1) < 1e-9 &&
                    Math.abs(A.x1 - B.x0) < 1e-9
                ) {
                    rectangles[i] = {
                        x0: A.x0,
                        y0: A.y0,
                        x1: B.x1,
                        y1: A.y1
                    };

                    rectangles.splice(j, 1);

                    changed = true;
                    break outer;
                }

                // Same Y range, touching horizontally in reverse
                if (
                    Math.abs(A.y0 - B.y0) < 1e-9 &&
                    Math.abs(A.y1 - B.y1) < 1e-9 &&
                    Math.abs(B.x1 - A.x0) < 1e-9
                ) {
                    rectangles[i] = {
                        x0: B.x0,
                        y0: A.y0,
                        x1: A.x1,
                        y1: A.y1
                    };

                    rectangles.splice(j, 1);

                    changed = true;
                    break outer;
                }
            }
        }
    }


    /*
     * Merge vertically adjacent rectangles.
     */
    changed = true;

    while (changed) {

        changed = false;

        outer:
        for (let i = 0; i < rectangles.length; i++) {

            for (let j = i + 1; j < rectangles.length; j++) {

                const A = rectangles[i];
                const B = rectangles[j];

                // Same X range, touching vertically
                if (
                    Math.abs(A.x0 - B.x0) < 1e-9 &&
                    Math.abs(A.x1 - B.x1) < 1e-9 &&
                    Math.abs(A.y1 - B.y0) < 1e-9
                ) {
                    rectangles[i] = {
                        x0: A.x0,
                        y0: A.y0,
                        x1: A.x1,
                        y1: B.y1
                    };

                    rectangles.splice(j, 1);

                    changed = true;
                    break outer;
                }

                // Same X range, touching vertically in reverse
                if (
                    Math.abs(A.x0 - B.x0) < 1e-9 &&
                    Math.abs(A.x1 - B.x1) < 1e-9 &&
                    Math.abs(B.y1 - A.y0) < 1e-9
                ) {
                    rectangles[i] = {
                        x0: A.x0,
                        y0: B.y0,
                        x1: A.x1,
                        y1: A.y1
                    };

                    rectangles.splice(j, 1);

                    changed = true;
                    break outer;
                }
            }
        }
    }

    return rectangles;
}



function computeColumnPlan(data, opts){
  opts = Object.assign({
    unitsPerFoot: 6.4,
    minSpanFt: 10,
    maxSpanFt: 18,
    exteriorColumnSizeFt: 1.0,
    interiorColumnSizeFt: 1.0,
    interiorProjectionFt: 0.5,
    sliverFactor: 0.6,
    probeFt: 1.0,
    cornerEpsFt: 0.75,   // how close two run-endpoints must be to count as the "same" corner
  }, opts||{});

  const U = opts.unitsPerFoot;
  const MIN_SPAN = opts.minSpanFt * U;
  const MAX_SPAN = opts.maxSpanFt * U;
  const EXT_SIZE = opts.exteriorColumnSizeFt * U;
  const INT_SIZE = opts.interiorColumnSizeFt * U;
  const PROJECT  = opts.interiorProjectionFt * U;
  const PROBE    = opts.probeFt * U;
  const CORNER_EPS = opts.cornerEpsFt * U;

  const wallDepth = data.spec.meta.wall_depth;
  const geo = data.geometry_wkt;

  // ---------- room registry ----------
  function permutations(arr){
    if (arr.length<=1) return [arr];
    const out=[];
    for (let i=0;i<arr.length;i++){
      const rest = arr.slice(0,i).concat(arr.slice(i+1));
      for (const p of permutations(rest)) out.push([arr[i],...p]);
    }
    return out;
  }
  function matchPolygonsToRooms(polys, roomSpecs, canvasW, canvasH){
    const bxs = polys.map(bbox);
    const expected = roomSpecs.map(r => ({w:r.width_frac*canvasW, h:r.height_frac*canvasH}));
    let bestPerm=null, bestCost=Infinity;
    for (const perm of permutations([...Array(polys.length).keys()])){
      let cost=0;
      for (let i=0;i<perm.length;i++){
        const b=bxs[perm[i]], e=expected[i];
        cost += Math.abs(b.w-e.w) + Math.abs(b.h-e.h);
      }
      if (cost<bestCost){ bestCost=cost; bestPerm=perm; }
    }
    const out={};
    bestPerm.forEach((polyIdx, specIdx) => { out[roomSpecs[specIdx].id] = { poly: polys[polyIdx], bbox: bxs[polyIdx] }; });
    return out;
  }
  const canvasW = data.spec.meta.canvas_size[0], canvasH = data.spec.meta.canvas_size[1];
  const typeToRooms = {};
  for (const r of data.spec.rooms) (typeToRooms[r.type] = typeToRooms[r.type]||[]).push(r);
  const rooms = {};
  for (const type of Object.keys(typeToRooms)){
    const polys = parseWKT(geo[type]);
    const specs = typeToRooms[type];
    const assign = matchPolygonsToRooms(polys, specs, canvasW, canvasH);
    for (const id of Object.keys(assign)) rooms[id] = { ...assign[id], type };
  }
  function roomAt(pt){
    for (const id of Object.keys(rooms)) if (pointInPolygon(pt, rooms[id].poly)) return id;
    return null;
  }

  // ---------- openings ----------
  const doorFrontBoxes = [];
  ['door','front_door'].forEach(k=> parseWKT(geo[k]).forEach(p=>doorFrontBoxes.push(bbox(p))));
  const windowBoxes = parseWKT(geo.window).map(bbox);
  function clashes(rectBB, list, pad){
    pad = pad||0;
    return list.some(o => rectBB.x0 < o.maxX+pad && rectBB.x1 > o.minX-pad && rectBB.y0 < o.maxY+pad && rectBB.y1 > o.minY-pad);
  }

  // ---------- wall runs ----------
  const wallPolys = parseWKT(geo.wall);
  let runs = [];
  wallPolys.forEach(poly=>{
    decomposeRectilinear(poly).forEach(r=>{
      const w=r.x1-r.x0, h=r.y1-r.y0;
      if (Math.min(w,h) < wallDepth*opts.sliverFactor) return;
      const horizontal = w >= h;
      runs.push({
        axis: horizontal ? 'h' : 'v',
        a0: horizontal ? r.x0 : r.y0, a1: horizontal ? r.x1 : r.y1,
        cross: horizontal ? (r.y0+r.y1)/2 : (r.x0+r.x1)/2,
        crossMin: horizontal ? r.y0 : r.x0, crossMax: horizontal ? r.y1 : r.x1,
        thickness: horizontal ? h : w,
      });
    });
  });
  runs.forEach(run=>{ run.length = run.a1-run.a0; });

  // classify sides
  runs.forEach(run=>{
    const samples = [0.15,0.5,0.85].map(t=>run.a0+(run.a1-run.a0)*t);
    const votes = {A:{}, B:{}};
    samples.forEach(a=>{
      let ptA, ptB;
      if (run.axis==='h'){ ptA=[a, run.crossMin-PROBE]; ptB=[a, run.crossMax+PROBE]; }
      else { ptA=[run.crossMin-PROBE, a]; ptB=[run.crossMax+PROBE, a]; }
      const rA=roomAt(ptA), rB=roomAt(ptB);
      votes.A[rA]=(votes.A[rA]||0)+1; votes.B[rB]=(votes.B[rB]||0)+1;
    });
    const winner = v => Object.keys(v).sort((x,y)=>v[y]-v[x])[0];
    run.sideA = winner(votes.A)==='null' ? null : winner(votes.A);
    run.sideB = winner(votes.B)==='null' ? null : winner(votes.B);
    run.kind = (run.sideA && run.sideB) ? 'interior' : 'exterior';
  });

  // merge collinear touching runs from different wall-polygons into one continuous run
  function tryMergeAll(list){
    let changed=true;
    while(changed){
      changed=false;
      outer:
      for (let i=0;i<list.length;i++){
        for (let j=i+1;j<list.length;j++){
          const A=list[i], B=list[j];
          if (A.axis!==B.axis) continue;
          if (Math.abs(A.cross-B.cross) > 0.75) continue;
          const touch = Math.abs(A.a1-B.a0) < 0.75 || Math.abs(B.a1-A.a0) < 0.75;
          if (!touch) continue;
          const merged = {
            axis:A.axis, a0:Math.min(A.a0,B.a0), a1:Math.max(A.a1,B.a1),
            cross:(A.cross+B.cross)/2, crossMin:Math.min(A.crossMin,B.crossMin), crossMax:Math.max(A.crossMax,B.crossMax),
            thickness:Math.max(A.thickness,B.thickness),
            sideA:A.sideA||B.sideA, sideB:A.sideB||B.sideB,
          };
          merged.length = merged.a1-merged.a0;
          merged.kind = (merged.sideA && merged.sideB) ? 'interior' : 'exterior';
          list.splice(j,1); list.splice(i,1,merged);
          changed=true; break outer;
        }
      }
    }
    return list;
  }
  runs = tryMergeAll(runs);

  function runPoint(run, along){ return run.axis==='h' ? [along, run.cross] : [run.cross, along]; }

  // ---------- 1. collect every run endpoint, cluster into shared corners/junctions ----------
  const rawPoints = [];
  runs.forEach((run, ri)=>{
    rawPoints.push({p:runPoint(run, run.a0), runIdx:ri, end:'a0'});
    rawPoints.push({p:runPoint(run, run.a1), runIdx:ri, end:'a1'});
  });
  const clusters = []; // {p:[x,y], members:[...]}
  rawPoints.forEach(rp=>{
    let c = clusters.find(c=>dist(c.p, rp.p) < CORNER_EPS);
    if (!c){ c = {p:rp.p, members:[]}; clusters.push(c); }
    c.members.push(rp);
  });

  // a cluster is a genuine solid wall-to-wall junction ("hard") only if it is
  // where 2+ *different* runs actually meet. A cluster made of a single run's
  // dangling end ("soft") usually just means that run terminates into a door
  // or window opening -- still needs an end column, but that column is free
  // to slide a little to stay clear of the opening, same as an intermediate.
  function clusterHardness(c){
    const distinctRuns = new Set(c.members.map(m=>m.runIdx));
    return distinctRuns.size >= 2 ? 'hard' : 'soft';
  }

  // ---------- 2. for every run, gather ALL cluster anchors that lie on it ----------
  //    (its own two endpoints, plus any other run's endpoint that lands
  //     mid-span on this run, i.e. a T-junction) ----------
  runs.forEach((run, ri)=>{
    const tol = run.thickness/2 + CORNER_EPS;
    const anchorMap = new Map(); // along -> 'hard'|'soft'
    anchorMap.set(run.a0, 'soft'); anchorMap.set(run.a1, 'soft');
    clusters.forEach(c=>{
      const along = run.axis==='h' ? c.p[0] : c.p[1];
      const cross = run.axis==='h' ? c.p[1] : c.p[0];
      if (along >= run.a0-CORNER_EPS && along <= run.a1+CORNER_EPS && Math.abs(cross-run.cross) <= tol){
        const clamped = Math.min(Math.max(along, run.a0), run.a1);
        const hardness = clusterHardness(c);
        const prev = anchorMap.get(clamped);
        anchorMap.set(clamped, (prev==='hard' || hardness==='hard') ? 'hard' : hardness);
      }
    });
    run.anchors = [...anchorMap.keys()].sort((a,b)=>a-b);
    run.anchorHardness = anchorMap;
  });

  // ---------- 3. fill max-span gaps between consecutive anchors with intermediate columns ----------
  const candidatePositions = []; // {run, along}
  runs.forEach(run=>{
    for (let i=0;i<run.anchors.length-1;i++){
      const g0=run.anchors[i], g1=run.anchors[i+1];
      const gap = g1-g0;
      if (i===0) candidatePositions.push({run, along:g0, mandatory:true, hard: run.anchorHardness.get(g0)==='hard'});
      if (gap > MAX_SPAN){
        let n = Math.ceil(gap/MAX_SPAN);
        while (n>1 && gap/n < MIN_SPAN) n--;
        for (let k=1;k<n;k++) candidatePositions.push({run, along:g0+gap*k/n, mandatory:false, hard:false});
      }
      candidatePositions.push({run, along:g1, mandatory:true, hard: run.anchorHardness.get(g1)==='hard'});
    }
    if (run.anchors.length===1) candidatePositions.push({run, along:run.anchors[0], mandatory:true, hard:false});
  });

  // ---------- 4. build column footprints ----------
  function footprintFor(run, along, size){
    let along0=along-size/2, along1=along+size/2;
    along0=Math.max(along0, run.a0); along1=Math.min(along1, run.a1);
    // only fall back to the unclamped (centered) footprint when clamping has
    // truly eaten most of the column -- e.g. a run shorter than the column
    // itself -- not on ordinary floating-point rounding right at a run's own
    // endpoint (where along1-along0 should legitimately equal size/2).
    if (along1-along0 < size*0.35){ along0=along-size/2; along1=along+size/2; }
    let cross0,cross1;
    if (run.kind==='interior'){ cross0=run.cross-run.thickness/2-PROJECT; cross1=run.cross+run.thickness/2+PROJECT; }
    else { cross0=run.crossMin; cross1=run.crossMax; }
    return run.axis==='h' ? {x0:along0,x1:along1,y0:cross0,y1:cross1} : {x0:cross0,x1:cross1,y0:along0,y1:along1};
  }

  let raw = candidatePositions.map((c,idx)=>{
    const size = c.run.kind==='interior' ? INT_SIZE : EXT_SIZE;
    let bb = footprintFor(c.run, c.along, size);
    if (clashes(bb, doorFrontBoxes, 0)){
      // soft/intermediate anchors are free to slide; hard (true two-wall
      // junction) anchors are only nudged as a last-resort fallback, since
      // moving them off the real corner is a bigger compromise.
      const step = wallDepth*0.6; let found=false;
      for (let s=1;s<=8 && !found;s++){
        for (const dir of [1,-1]){
          const a2 = c.along + dir*step*s;
          if (a2 < c.run.a0 || a2 > c.run.a1) continue;
          const cand = footprintFor(c.run, a2, size);
          if (!clashes(cand, doorFrontBoxes, 0)){ bb=cand; found=true; break; }
        }
      }
    }
    return { runIdx: runs.indexOf(c.run), axis:c.run.axis, kind:c.run.kind, sideA:c.run.sideA, sideB:c.run.sideB, along:c.along, mandatory:c.mandatory, hard:c.hard, bbox:bb };
  });

  const rawSnapshot = raw.map(c => JSON.parse(JSON.stringify(c)));

  // ---------- 5. merge columns that coincide (shared corner between two runs) ----------
  const merged = [];
  raw.forEach(c=>{
    const cx=(c.bbox.x0+c.bbox.x1)/2, cy=(c.bbox.y0+c.bbox.y1)/2;
    const dup = merged.find(m=>{
      const mx=(m.bbox.x0+m.bbox.x1)/2, my=(m.bbox.y0+m.bbox.y1)/2;
      return Math.hypot(cx-mx,cy-my) < CORNER_EPS*2 + Math.min(EXT_SIZE,INT_SIZE)*0.15;
    });
    if (dup){
      dup.runs = dup.runs || [dup.runIdx]; dup.runs.push(c.runIdx);
      // Two runs sharing a physical corner: the merged column's footprint is
      // the UNION of both contributing footprints (never just one, and never
      // discard axis info -- a corner column is genuinely 2D, not a single run).
      dup.bbox = { x0:Math.min(dup.bbox.x0,c.bbox.x0), y0:Math.min(dup.bbox.y0,c.bbox.y0), x1:Math.max(dup.bbox.x1,c.bbox.x1), y1:Math.max(dup.bbox.y1,c.bbox.y1) };
      if (dup.axis !== c.axis) dup.axis = 'corner';
      if (c.kind==='interior') dup.kind = 'interior';
      dup.mandatory = dup.mandatory || c.mandatory;
      dup.hard = dup.hard || c.hard;
    } else {
      c.runs = [c.runIdx];
      merged.push(c);
    }
  });
  // ---------- 6. rebuild true corner footprints from the actual wall bands ----------
  //    Unioning independently-clamped straight-run footprints can overshoot
  //    the real wall mass right at a tight corner (two anchors only a few
  //    units apart). The wall material at a corner is exactly the overlap of
  //    the horizontal run's thickness band and the vertical run's thickness
  //    band, so rebuilding from those bands is always safely contained.
  merged.forEach(c=>{
    const contribRuns = [...new Set(c.runs)].map(ri=>runs[ri]);
    const hRuns = contribRuns.filter(r=>r.axis==='h');
    const vRuns = contribRuns.filter(r=>r.axis==='v');
    if (hRuns.length===0 || vRuns.length===0) return; // not a true 2-axis corner, leave as-is
    let x0 = Math.min(...vRuns.map(r=>r.crossMin));
    let x1 = Math.max(...vRuns.map(r=>r.crossMax));
    let y0 = Math.min(...hRuns.map(r=>r.crossMin));
    let y1 = Math.max(...hRuns.map(r=>r.crossMax));
    if (c.kind==='interior'){ x0-=PROJECT; x1+=PROJECT; y0-=PROJECT; y1+=PROJECT; }
    c.bbox = {x0,y0,x1,y1};
    c.axis = 'corner';
  });

  merged.forEach((c,i)=> c.id = `col_${i}`);

  return { columns: merged, runs, rooms, wallDepth, raw: rawSnapshot, scale:{unitsPerFoot:U, MIN_SPAN, MAX_SPAN} };
}

