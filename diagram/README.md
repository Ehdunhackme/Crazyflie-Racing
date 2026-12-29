# Flight inspector

The standalone viewer in [Flight.html](../Flight.html) contains this React inspector, the camera masks and the recorded decisions. Use the slider to pause the recording at a particular control step. The [single-page architecture](../Architecture.svg) shows all three paths together.

The [figure exporter](../lab/pulse/figure.py) reconstructs the data from [the scored flight](../lab/pulse/demo/). Run `python -m pulse.figure` from lab. The [full-size graphic](../figures/architecture.png) uses the observation at 2.8 seconds and the recorded control traces.


To recreate the single SVG, PDF and PNG, run the following from this folder with Node.js 22 or newer.

    npm install
    npx playwright install chromium
    npm run draw

The renderer writes to output/. Set BROWSER_CHANNEL to msedge to use an installed Edge browser instead.
