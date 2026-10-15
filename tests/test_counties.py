from energywise.common.counties import CA_COUNTIES, COUNTY_FIPS, county_fips, normalize_county_name


def test_58_counties_with_odd_alphabetical_fips():
    assert len(CA_COUNTIES) == 58
    assert list(CA_COUNTIES) == sorted(CA_COUNTIES)
    assert COUNTY_FIPS["ALAMEDA"] == "06001"
    assert COUNTY_FIPS["LOS ANGELES"] == "06037"
    assert COUNTY_FIPS["SAN DIEGO"] == "06073"
    assert COUNTY_FIPS["YUBA"] == "06115"


def test_normalize_county_name_variants():
    assert normalize_county_name("  Los   Angeles County ") == "LOS ANGELES"
    assert normalize_county_name("san diego") == "SAN DIEGO"
    assert county_fips("Imperial County") == "06025"
    assert county_fips("Atlantis") is None
