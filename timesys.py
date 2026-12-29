from math import floor,modf

pi = 3.14159265359

def calendar2JD(yr,mo,d,h,mi,s):
    JD_0 = 1721013.5 + 367*yr - floor(7/4*(yr + floor(((mo+9)/12)))) + floor(275*mo/9) + d
    JD = JD_0 + ((s/60+mi)/60+h)/24

    return JD

def utc2tai(jd_utc, delta_at):
    return jd_utc + delta_at/86400

def tai2tt(jd_tai):
    return jd_tai + 32.184

def utc2ut1(jd_utc,delta_ut1):
    return jd_utc+delta_ut1/86400

def tai2gpst(jd_tai):
    return jd_tai-19

def theta_from_ut1(JD_UT1):
    D_U = JD_UT1 - 2451545.0
    JD_UT1_f, JD_UT1_w = modf(JD_UT1)
    theta_out = 0.7790572732640 + 0.00273781191135448*D_U + JD_UT1_f
    return 2 * pi * (theta_out % 1)
