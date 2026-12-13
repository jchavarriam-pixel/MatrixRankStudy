"""Translate database IDs into manuscript IDs and share plot styles. Never reapply this mapping to manuscript IDs."""
import re

IDS = {f'M{i:02}': f'M{1 if i == 15 else 2 if i == 14 else i + 2 if i < 14 else i}'
       for i in range(1, 26)}
INVERSE = {value: key for key, value in IDS.items()}
ORDER = sorted(IDS, key=lambda key: int(IDS[key][1:]))
NAMES = dict(zip(ORDER, [
    'NumPy', 'LUP externo (Python)', 'RankLU acelerada', 'LU preordenada',
    'LU adaptativa rook', 'LU multistart', 'LU mezclada', 'LU rook',
    'LU completa', 'QR pivotada', 'QR truncada', 'GELSY', 'Sketch rápido',
    'Gram–Cholesky', 'Bilateral rápido', 'Mezcla + QR', 'Multistart + QR',
    'Paneles normas', 'Paneles QR', 'LU adaptativa completa', 'Gram + QR',
    'Sketch equilibrado', 'Sketch reortogonalizado', 'Bilateral equilibrado',
    'Bilateral reortogonalizado']))
COLORS = dict(zip(ORDER, [
    '#222222', '#a65628', '#999999', '#bcbd22', '#e377c2', '#8c564b',
    '#17becf', '#c49c94', '#7f7f7f', '#0072b2', '#009e73', '#cc79a7',
    '#9467bd', '#e69f00', '#8c6bb1', '#56b4e9', '#d55e00', '#637939',
    '#843c39', '#332288', '#882255', '#66a61e', '#a6d854', '#7570b3', '#b3a2d0']))
MARKERS = {key: ['o', 's', '^', 'D', 'v', 'P', 'X', '*', '+'][i % 9]
           for i, key in enumerate(ORDER)}
STYLES = {key: ['-', '--', '-.', ':'][i % 4] for i, key in enumerate(ORDER)}

def relabel(text):
    """Convert stored labels to paper labels in a single pass."""
    return re.sub(r'\bM\d{2}\b', lambda match: IDS[match[0]], text)

def finish_labels(fig):
    """Apply the publication numbering to the plot text before export."""
    from matplotlib.text import Text
    updates = []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            labels = [obj.get_text() for obj in axis.get_ticklabels()]
            if any(re.search(r'\bM\d{2}\b', label) for label in labels):
                updates.append((axis, axis.get_ticklocs(), [relabel(label) for label in labels]))
    for obj in fig.findobj(match=Text):
        obj.set_text(relabel(obj.get_text()))
    for axis, locs, labels in updates:
        axis.set_ticks(locs, labels=labels)
