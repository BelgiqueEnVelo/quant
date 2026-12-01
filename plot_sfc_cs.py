# Modified from Seb's code

# Housekeeping
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs


def plot_sfc_cs(grid_data,plot_data,label: str = 'Data'):
    # grid_data should be an xarray dataset, and can be created by running
    # grid_data = xr.open_dataset('GC_Output/c48_grid.nc')
    # plot_data must have dimensions [6, N, N] where N is the resolution of
    # the cubed-sphere grid (usually 48, a.k.a. a C48 grid)
    # label is optional
    cs_lons = grid_data['lon'].values
    cs_lats = grid_data['lat'].values

    # Generate a set of axes using a geographical projection
    f, ax = plt.subplots(1,1,figsize=(12,6),subplot_kw={'projection': ccrs.PlateCarree()})

    # Prepare to store the result of plotting each of the six faces
    im_vec = []
    vmax = np.nanmax(np.abs(plot_data))
    clim = [-vmax, vmax]

    # Iterate over the six faces
    for i_f in range(6):
        # Plot just the data on this face, using this face's lat/lon data
        im = ax.pcolormesh(cs_lons[i_f,...],cs_lats[i_f,...],plot_data[i_f,...], cmap='RdBu_r',vmin=clim[0],vmax=clim[1],transform=ccrs.PlateCarree())
        im_vec.append(im)

    cax = ax.inset_axes((0.0, -0.12, 1.0, 0.05))  # [left, bottom, width, height] relative to map
    cb = plt.colorbar(im, cax=cax, orientation='horizontal')
    cb.set_label(label)
    ax.coastlines()
    return f, ax, im_vec, cb
