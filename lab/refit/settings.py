"""Fixed development menu. Rebuilt from shortlist.profiles()."""
PROFILES={
    'plain':{'observer': 'learned', 'lag': -1, 'factor': 1.0, 'weight': 18.0, 'scale': 1.0, 'lo': 0.24, 'high': 0.44, 'stale_only': False, 'guard': False},
    'moderate':{'observer': 'learned', 'lag': -1, 'factor': 1.25, 'weight': 18.0, 'scale': 1.0, 'lo': 0.24, 'high': 0.44, 'stale_only': False, 'guard': False},
    'limited':{'observer': 'learned', 'lag': -1, 'factor': 1.75, 'weight': 18.0, 'scale': 1.0, 'lo': 0.24, 'high': 0.44, 'stale_only': False, 'guard': True},
    'guarded':{'observer': 'learned', 'lag': 4, 'factor': 1.75, 'weight': 18.0, 'scale': 1.0, 'lo': 0.24, 'high': 0.44, 'stale_only': True, 'guard': True},
}
