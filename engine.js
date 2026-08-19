'use strict';

/**
 * Parse POLYGON / MULTIPOLYGON WKT into an array of coordinate rings.
 *
 * Returns:
 *   [
 *     [[x,y], [x,y], ...],
 *     [[x,y], [x,y], ...],
 *     ...
 *   ]
 */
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


module.exports = {
    parseWKT,
    bbox,
    pointInPolygon,
    decomposeRectilinear
};