"""Phase 1: save the NYC borough polygons (nybb) as data/external/nybb.gpkg."""
import geodatasets
import geopandas as gpd

from cbr.config import load_config

cfg = load_config()
out = cfg["paths"]["external"] / "nybb.gpkg"
out.parent.mkdir(parents=True, exist_ok=True)
gdf = gpd.read_file(geodatasets.get_path("nybb"))
print("CRS:", gdf.crs, "features:", len(gdf), list(gdf.iloc[:, 1]) if gdf.shape[1] > 1 else "")
gdf.to_file(out, driver="GPKG")
