"""
resplan_utils.py — Matplotlib floor plan plotter for ResPlan dataset geometry.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Patch
from shapely import wkt
from shapely.geometry import Polygon, MultiPolygon

# Room color palette
ROOM_COLORS = {
    'living': '#f4e6cf',
    'bedroom': '#dbe6ee',
    'kitchen': '#dfe9d6',
    'bathroom': '#e6dfee',
    'balcony': '#e9e6dc',
    'corridor': '#f8f4eb',
    'wall': '#2b2d35',
    'door': '#a3620d',
    'front_door': '#e65100',
    'window': '#64b5f6',
    'inner': '#ffffff'
}

ROOM_LABELS = {
    'living': 'Living Room',
    'bedroom': 'Bedroom',
    'kitchen': 'Kitchen',
    'bathroom': 'Bathroom',
    'balcony': 'Balcony',
    'corridor': 'Corridor',
    'wall': 'Walls',
    'door': 'Interior Door',
    'front_door': 'Front Door',
    'window': 'Window'
}


def _draw_geom(ax, geom, fill_color, edge_color='#22252b', alpha=0.9, lw=1.2):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        polys = [geom]
    elif isinstance(geom, MultiPolygon):
        polys = list(geom.geoms)
    else:
        polys = []

    for poly in polys:
        ext_coords = list(poly.exterior.coords)
        patch = MplPolygon(ext_coords, closed=True, facecolor=fill_color, edgecolor=edge_color, alpha=alpha, linewidth=lw)
        ax.add_patch(patch)


def plot_plan(plan_dict, ax=None, legend=True, title="Floor Plan"):
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 9), facecolor='#faf8f3')
    else:
        fig = ax.figure

    ax.set_facecolor('#faf8f3')

    # Draw order
    draw_order = ['inner', 'living', 'bedroom', 'kitchen', 'bathroom', 'balcony', 'corridor', 'wall', 'door', 'front_door', 'window']
    legend_patches = []

    for key in draw_order:
        if key not in plan_dict:
            continue
        geom = plan_dict[key]
        if isinstance(geom, str):
            try:
                geom = wkt.loads(geom)
            except Exception:
                continue

        color = ROOM_COLORS.get(key, '#dddddd')
        edge = '#111318' if key in ('wall', 'door', 'front_door') else '#555555'
        lw = 2.0 if key == 'wall' else 1.0

        _draw_geom(ax, geom, fill_color=color, edge_color=edge, lw=lw)

        label = ROOM_LABELS.get(key, key.capitalize())
        if key in ('living', 'bedroom', 'kitchen', 'bathroom', 'balcony'):
            legend_patches.append(Patch(facecolor=color, edgecolor='#333', label=label))

    ax.autoscale_view()
    ax.set_aspect('equal')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold', pad=12, color='#22252b', fontfamily='sans-serif')

    if legend and legend_patches:
        ax.legend(handles=legend_patches, loc='upper right', framealpha=0.9, facecolor='#ffffff', edgecolor='#c9c3b4', fontsize=9)

    return fig, ax
