"""All three lineages get all settings and the same validation budget."""
FAMILIES=('joint','motion','policy')
PROFILES={
    'ease':dict(weight=9.),
    'late':dict(weight=18.),
    'mild':dict(weight=18.,pace='mild'),
    'reserve':dict(weight=18.,pace='reserve'),
    'fixed':dict(weight=18.,pace='fixed')
}
