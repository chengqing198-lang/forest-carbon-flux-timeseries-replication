# Public Data Sources and Provenance

All empirical benchmarks in this replication package derive from publicly archived scientific datasets. Raw census and satellite cubes are excluded from this lightweight software archive (`< 25 MB`) and can be retrieved directly from their primary repositories:

1. **Global Forest Biodiversity Initiative v3 (GFB3) Biomass Demography (476,326 plot intervals, 2001–2024)**
   - Liang, J. (2026). *Global forest aboveground biomass demography: derived plot-level dataset*. Figshare. https://doi.org/10.6084/m9.figshare.32817350.v1
2. **Global Forest Eddy-Covariance NEE Synthesis (151 forest towers, 1,143 annual site-years)**
   - Huang, N. & Shi, Y. (2026). *Dataset and code for estimating global site-level net ecosystem exchange with a geographically weighted XGBoost framework*. Zenodo. https://doi.org/10.5281/zenodo.21635729
3. **Pantropical Permanent Intact-Forest Plots (514 plots, 1,566 intervals across Amazonia and Africa)**
   - Hubau, W. et al. (2020). *Asynchronous carbon sink saturation in African and Amazonian tropical forests*. Nature 579, 80–87. ForestPlots.net Data Package: https://doi.org/10.5521/Forestplots.net/2019_1
4. **NEON Woody Plant Vegetation Structure & Repeat 1-m Airborne LiDAR (418 temperate plots, 134 matched repeat-ALS pairs)**
   - National Ecological Observatory Network (NEON), DP1.10098.001 & DP3.30015.001 (https://data.neonscience.org/).
5. **La Selva Old-Growth Tropical Forest Annual Censuses (20-year climate-demography panel)**
   - Clark, D. A. & Clark, D. B. La Selva Biological Station long-term old-growth forest census archive.
6. **24-Year Annual Satellite & Climate Forcing Cubes (2001–2024)**
   - Hansen Global Forest Change v1.11, MODIS MOD13A2/MOD15A2H/MCD64A1, ERA5-Land, TerraClimate, and SRTM terrain extracted via Google Earth Engine (`scripts/pipeline/01_extract_global_flux_timeseries_cube.py`).
7. **Cartographic Coastlines**
   - Natural Earth 1:110m Land Vectors (Public Domain / CC0, https://www.naturalearthdata.com/).
