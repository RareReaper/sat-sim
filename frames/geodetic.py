from math import sqrt,sin,cos,atan2

# Constants(WGS 84 Ellipsoid)
a = 6378137.0
f = 1 / (298.257223563)
e = sqrt(f * (2-f))

def geodetic2ecef(lat, lon, h):
    N = a / (sqrt(1-(e**2 * (sin(lat)**2))))

    x = (N+h) * cos(lat) * cos(lon)
    y = (N+h) * cos(lat) * sin(lon)
    z = (N * (1-e**2) + h) * sin(lat)

    return [x,y,z]

def ecef2geodetic(r_E):
    lon = atan2(r_E[1],r_E[0])

    p = sqrt(r_E[0]**2 + r_E[1]**2)
    phi = atan2(r_E[2], p*(1-e**2))
    done = False
    for _ in range(10):
        N = a / (sqrt(1-e**2 * sin(phi)**2))
        phi_new = atan2(r_E[2] + e**2 * N * sin(phi), p)
        done = abs(phi_new - phi) < 1e-12
        phi = phi_new
        if (done):
            break

    h = p * cos(phi) + r_E[2] * sin(phi) - a * sqrt(1 - e**2 * sin(phi)**2)
    lat = phi
    return lat,lon, h
