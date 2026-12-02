RED, GREEN, BLUE, NIR, RE1, RE2, RE3, SWIR16, SWIR22 = range(9)

BAND_NAMES = ["red", "green", "blue", "nir", "rededge1", "rededge2", "rededge3", "swir16", "swir22"]
SENTINEL2_NAME = {RED: "B04", GREEN: "B03", BLUE: "B02", NIR: "B08",
                  RE1: "B05", RE2: "B06", RE3: "B07", SWIR16: "B11", SWIR22: "B12"}

NATIVE_10M_IDX = [RED, GREEN, BLUE, NIR]
NATIVE_20M_IDX = [RE1, RE2, RE3, SWIR16, SWIR22]


def ndvi(arr):
    return (arr[..., NIR, :, :] - arr[..., RED, :, :]) / (arr[..., NIR, :, :] + arr[..., RED, :, :] + 1e-6)


def ndwi_mcfeeters(arr):
    return (arr[..., GREEN, :, :] - arr[..., NIR, :, :]) / (arr[..., GREEN, :, :] + arr[..., NIR, :, :] + 1e-6)


def mndwi(arr):
    return (arr[..., GREEN, :, :] - arr[..., SWIR16, :, :]) / (arr[..., GREEN, :, :] + arr[..., SWIR16, :, :] + 1e-6)


def ndmi(arr):
    return (arr[..., NIR, :, :] - arr[..., SWIR16, :, :]) / (arr[..., NIR, :, :] + arr[..., SWIR16, :, :] + 1e-6)


def swir_ratio(arr):
    return arr[..., SWIR16, :, :] / (arr[..., SWIR22, :, :] + 1e-6)
