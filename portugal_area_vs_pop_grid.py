# -*- coding: utf-8 -*-
"""
Created on Thu Jun 11 13:54:43 2026

@author: miguelrosa

The following script is designed to stream open-source geospatial assets 
directly from GitHub to generate side-by-side geographic area and population 
grid maps for Continental Portugal at a 100m resolution.
"""

# =============================================================================
# Modules
# =============================================================================
import rasterio
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


from shapely.geometry import box
from rasterio.features import rasterize

# =============================================================================
# Namelist
# =============================================================================
url_github_vector = 'https://raw.githubusercontent.com/miguel-f-rosa/portugal-map-data/main/ne_10m_admin_1_states_provinces.zip'
url_github_raster = 'https://raw.githubusercontent.com/miguel-f-rosa/portugal-map-data/main/portugal_cropped_pop_100m.tif'

# =============================================================================
# Functions
# =============================================================================
def generate_area_matrix(portugal_gdf, rows, cols):
    """Rasterizes vector district boundaries into an area-proportional matrix."""
    bounds = portugal_gdf.total_bounds  ## [xmin, ymin, xmax, ymax]
    min_x, min_y, max_x, max_y = bounds

    x_centers = np.linspace(min_x, max_x, cols)
    y_centers = np.linspace(min_y, max_y, rows)

    ## List of all grid cell points as a GeoDataFrame
    grid_points = []
    for r in range(rows):
        y_val = y_centers[(rows - 1) - r]  ## Reverse Y indexing so row 0 is North
        for c in range(cols):
            x_val = x_centers[c]
            cell_geom = box(x_val - (x_centers[1]-x_centers[0])/2, y_val - (y_centers[1] - y_centers[0]) / 2, x_val + (x_centers[1] - x_centers[0]) / 2, y_val + (y_centers[1] - y_centers[0]) / 2)
            grid_points.append({'row': r, 'col': c, 'geometry': cell_geom})

    grid_gdf = gpd.GeoDataFrame(grid_points, crs = portugal_gdf.crs)
    joined = gpd.sjoin(grid_gdf, portugal_gdf[['district_id', 'geometry']], how = 'left', predicate = 'intersects')

    matrix = np.zeros((rows, cols))
    for _, row_data in joined.iterrows():
        if not np.isnan(row_data['district_id']):
            matrix[int(row_data['row']), int(row_data['col'])] = int(row_data['district_id'])
    return matrix


def generate_population_matrix(portugal_gdf, github_raster_url):
    """Merges population rasters and filters active grid cells containing human settlement."""
    with rasterio.open(github_raster_url) as src:
        portugal_raster_crs = portugal_gdf.to_crs(src.crs)
        
        from rasterio.mask import mask
        mosaic_array, mosaic_transform = mask(src, portugal_raster_crs.geometry.values, crop = True)
        population_data = mosaic_array[0]

        shapes = ((geom, int(uid)) for geom, uid in zip(portugal_raster_crs.geometry, portugal_raster_crs.district_id))
        district_grid = rasterize(shapes = shapes, out_shape = population_data.shape, transform = mosaic_transform, fill = 0, all_touched = True)

    pop_render_grid = np.zeros(population_data.shape)
    pop_render_grid[(population_data > 0) & (district_grid > 0)] = district_grid[(population_data > 0) & (district_grid > 0)]

    ## Crop empty peripheral data frames
    active_rows = np.any(pop_render_grid > 0, axis=1)
    active_cols = np.any(pop_render_grid > 0, axis=0)
    cropped = pop_render_grid[active_rows][:, active_cols]
    
    ## Downsample the dense 100m grid slightly (10x stride) to match a crisp presentation infographic look
    return cropped[::10, ::10]

# =============================================================================
# Dictionaries
# =============================================================================
colors_dict = {
    'Viana do Castelo': '#F4D068', 'Braga': '#4A90E2', 'Vila Real': '#FFB7B2', 
    'Bragança': '#B5A642', 'Porto': '#E05A60', 'Viseu': '#4D9A85', 
    'Guarda': '#FFAAA6', 'Aveiro': '#F7C6DF', 'Coimbra': '#A07855', 
    'Castelo Branco': '#99CCF2', 'Leiria': '#F3D352', 'Santarém': '#DE5D65',
    'Lisboa': '#807F7F', 'Portalegre': '#5BA85A', 'Setúbal': '#95D1C5', 
    'Évora': '#F7DC6F', 'Beja': '#4F81BD', 'Faro': '#FFC085'
}

# =============================================================================
# Script
# =============================================================================
if __name__ == "__main__":
## Grid resolution configs for the Geographic Area map
    grid_rows = 65
    grid_cols = 30

    vsi_url = f'zip+{url_github_vector}'
    world = gpd.read_file(vsi_url)
    
    portugal = world[world['iso_a2'] == 'PT'].copy()
    portugal = portugal[~portugal['name'].isin(['Azores', 'Madeira'])]

    district_names_list = list(colors_dict.keys())
    name_to_id = {name: idx + 1 for idx, name in enumerate(district_names_list)}
    portugal['district_id'] = portugal['name'].map(name_to_id)

    ## Compute matrices via cloud streams
    area_matrix = generate_area_matrix(portugal, grid_rows, grid_cols)
    cropped_pop_grid = generate_population_matrix(portugal, url_github_raster)

    custom_cmap = mcolors.ListedColormap(["#FFFFFF"] + list(colors_dict.values()))

    # -------------------------------------------------------------------------
    # Figure 1: Geographic Area Render Loop
    # -------------------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize = (9, 12), facecolor = '#FDFDFD')
    ax1.imshow(area_matrix, cmap = custom_cmap, vmin = 0, vmax = 18, origin = 'upper')
    
    ax1.set_xticks(np.arange(-0.5, grid_cols, 1), minor = True)
    ax1.set_yticks(np.arange(-0.5, grid_rows, 1), minor = True)
    ax1.grid(which = 'minor', color = '#E8E8E8', linestyle = '-', linewidth = 0.7)
    ax1.set_xticks([]); ax1.set_yticks([])

    for spine in ax1.spines.values():
        spine.set_color('#E2E2E2')
        spine.set_linewidth(0.5)

    for idx, name in enumerate(district_names_list):
        mask = (area_matrix == (idx + 1))
        if np.any(mask):
            y_i, x_i = np.where(mask)
            ax1.text(np.mean(x_i), np.mean(y_i), name, color = '#222222', fontsize = 8.5, fontweight = 'bold', ha = 'center', va = 'center')

    # -------------------------------------------------------------------------
    # Figure 2: Population Mesh Render Loop
    # -------------------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize = (9, 12), facecolor = '#FDFDFD')
    ax2.imshow(cropped_pop_grid, cmap = custom_cmap, vmin = 0, vmax = 18)
    
    ax2.set_xticks(np.arange(-0.5, cropped_pop_grid.shape[1], 5), minor = True)
    ax2.set_yticks(np.arange(-0.5, cropped_pop_grid.shape[0], 5), minor = True)
    ax2.grid(which = 'minor', color = '#EDEDED', linestyle = '-', linewidth = 0.5)
    ax2.set_xticks([]); ax2.set_yticks([])

    for spine in ax2.spines.values():
        spine.set_color('#E2E2E2')
        spine.set_linewidth(0.5)

    plt.show()