"""Append M16 through M25 in the order used by the stored plans. Keep Spanish labels stable across checkpoints."""
from ranklu_blocked import ranklu_blocked, ranklu_blocked_qr
from ranklu_adaptive import ranklu_adaptive_complete
from rank_gram_pstrf import rank_gram_qr
from rank_sketch_adaptive import rank_sketch_adaptive_balanced, rank_sketch_adaptive_reorthogonalized
from rankutv_blocked import rankutv_blocked_balanced, rankutv_blocked_reorthogonalized

from ranklu_randomized import ranklu_randomized_qr
from ranklu_multistart import ranklu_multistart_qr

REVISION = '2026-09-13-v3'
VARIANTS = [
    ('RankLU aleatorizado con respaldo QR', ranklu_randomized_qr, 'DGEMM + DGETRF + DGEQP3',
     'Mezcla rápida; QR de Z si no informa rango pleno. No verifica los casos de rango pleno.'),
    ('RankLU multistart con respaldo QR', ranklu_multistart_qr, 'DGETRF + DGEQP3',
     'Multistart rápido; QR de Z si no informa rango pleno. No verifica los casos de rango pleno.'),
    ('RankLU paneles normas BLAS3', ranklu_blocked, 'DGETRF + DTRSM + DGEMM',
     'Paneles de 32 columnas por norma; pivoteo completo escalar si un panel es deficiente.'),
    ('RankLU paneles QR BLAS3', ranklu_blocked_qr, 'DGEQP3 + DGETRF + DTRSM + DGEMM',
     'Selección de columnas con QR pivotada; más trabajo de selección, sin garantía universal de mayor acierto.'),
    ('RankLU adaptativo completo', ranklu_adaptive_complete, 'DGETRF + DGER',
     'GETRF y recuperación con pivoteo completo si el contador no indica rango pleno.'),
    ('RankGram con respaldo QR', rank_gram_qr, 'DSYRK + DPSTRF + DGEQP3',
     'Si Gram indica deficiencia, devuelve el rango QR de la matriz original. No certifica los casos de rango pleno.'),
    ('RankSketch equilibrado BLAS3', rank_sketch_adaptive_balanced, 'DGEMM + DGEQP3 + DORGQR',
     'Parada por residual global, QR pivotada de muestras y una reortogonalización.'),
    ('RankSketch reortogonalizado BLAS3', rank_sketch_adaptive_reorthogonalized, 'DGEMM + DGEQP3 + DORGQR',
     'Dos reortogonalizaciones y segunda proyección del residual; mayor trabajo numérico.'),
    ('RankUTV equilibrado BLAS3', rankutv_blocked_balanced, 'DGEMM + DGEQP3 + DORGQR',
     'Muestreo bilateral, parada global y una reortogonalización.'),
    ('RankUTV reortogonalizado BLAS3', rankutv_blocked_reorthogonalized, 'DGEMM + DGEQP3 + DORGQR',
     'Muestreo bilateral, dos reortogonalizaciones y segunda proyección del residual.'),
]

VARIANT_INFO = {name: ('Variante v2', core,
                       'BLAS 3 y respaldo BLAS 2' if 'paneles' in name or name == 'RankLU adaptativo completo' else 'BLAS 3', desc)
                for name, _, core, desc in VARIANTS}


def extra_methods():
    """Return the ten additional registry entries without dispatching inside a measured loop."""
    return [(name, 'rango', function) for name, function, _, _ in VARIANTS]
