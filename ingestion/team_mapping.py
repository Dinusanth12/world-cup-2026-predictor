"""Team name normalization and mapping for consistent lookups across APIs."""

import logging

logger = logging.getLogger(__name__)

# ISO 3166-1 alpha-3 country code to full name mapping
COUNTRY_CODE_TO_NAME = {
    "USA": "United States",
    "ENG": "England",
    "ESP": "Spain",
    "FRA": "France",
    "GER": "Germany",
    "ITA": "Italy",
    "BRA": "Brazil",
    "ARG": "Argentina",
    "MEX": "Mexico",
    "CAN": "Canada",
    "AUS": "Australia",
    "JPN": "Japan",
    "KOR": "South Korea",
    "CHN": "China",
    "IND": "India",
    "RUS": "Russia",
    "UKR": "Ukraine",
    "POL": "Poland",
    "NLD": "Netherlands",
    "BEL": "Belgium",
    "SWE": "Sweden",
    "NOR": "Norway",
    "DNK": "Denmark",
    "FIN": "Finland",
    "SVK": "Slovakia",
    "CZE": "Czech Republic",
    "HUN": "Hungary",
    "ROU": "Romania",
    "GRC": "Greece",
    "PRT": "Portugal",
    "TUR": "Turkey",
    "ISR": "Israel",
    "EGY": "Egypt",
    "ZAF": "South Africa",
    "NGA": "Nigeria",
    "CMR": "Cameroon",
    "GHA": "Ghana",
    "MAR": "Morocco",
    "TUN": "Tunisia",
    "KEN": "Kenya",
    "ZWE": "Zimbabwe",
    "UZB": "Uzbekistan",
    "IRN": "Iran",
    "IRQ": "Iraq",
    "SAU": "Saudi Arabia",
    "ARE": "United Arab Emirates",
    "QAT": "Qatar",
    "SGP": "Singapore",
    "THA": "Thailand",
    "MYS": "Malaysia",
    "IDN": "Indonesia",
    "PHL": "Philippines",
    "VNM": "Vietnam",
    "HKG": "Hong Kong",
    "TWN": "Taiwan",
    "MUS": "Mauritius",
    "SYC": "Seychelles",
    "PRY": "Paraguay",
    "URY": "Uruguay",
    "CHL": "Chile",
    "PER": "Peru",
    "COL": "Colombia",
    "VEN": "Venezuela",
    "ECU": "Ecuador",
    "BOL": "Bolivia",
    "CRI": "Costa Rica",
    "PAN": "Panama",
    "HND": "Honduras",
    "GTM": "Guatemala",
    "NIC": "Nicaragua",
    "SLV": "El Salvador",
    "JAM": "Jamaica",
    "TTO": "Trinidad and Tobago",
    "NZL": "New Zealand",
    "FJI": "Fiji",
    "PNG": "Papua New Guinea",
    "SVN": "Slovenia",
    "HRV": "Croatia",
    "SRB": "Serbia",
    "BIH": "Bosnia and Herzegovina",
    "MNE": "Montenegro",
    "ALB": "Albania",
    "MKD": "North Macedonia",
    "BGR": "Bulgaria",
    "KOS": "Kosovo",
    "WAL": "Wales",
    "SCO": "Scotland",
    "NIR": "Northern Ireland",
    "IRL": "Ireland",
    "CYP": "Cyprus",
    "MLT": "Malta",
}

# Common nickname mappings (e.g., "USA" -> "United States")
COMMON_NAME_ALIASES = {
    "US": "United States",
    "USA": "United States",
    "UK": "England",
    "South Korea": "Korea Republic",
    "Korea Republic": "South Korea",
    "Czech": "Czech Republic",
    "Holland": "Netherlands",
    "Bosnia": "Bosnia and Herzegovina",
}


def resolve_team_name(team_input: str) -> str:
    """
    Resolve a team name to its canonical form for API lookups.
    
    Tries multiple strategies:
    1. Direct match (already canonical)
    2. Country code mapping (e.g., USA -> United States)
    3. Common alias (e.g., UK -> England)
    
    Args:
        team_input: Input team name or code
        
    Returns:
        Canonical team name for API lookups
    """
    team = team_input.strip()
    
    # Try direct mapping first (country code)
    if team in COUNTRY_CODE_TO_NAME:
        return COUNTRY_CODE_TO_NAME[team]
    
    # Try common aliases
    if team in COMMON_NAME_ALIASES:
        return COMMON_NAME_ALIASES[team]
    
    # Try reverse lookup (in case input is already a full name)
    for code, name in COUNTRY_CODE_TO_NAME.items():
        if name.lower() == team.lower():
            return name
    
    # Return original if no mapping found
    return team


def get_team_search_candidates(team_input: str) -> list:
    """
    Get a list of candidate names to try in order for team lookups.
    Prioritizes full names for API searches (short codes can give false matches).
    
    Args:
        team_input: Input team name or code
        
    Returns:
        List of names to try in order (most likely first)
    """
    team = team_input.strip()
    candidates = []
    
    # Strategy 1: If input is a short code, map it to full name and try that first
    if team.upper() in COUNTRY_CODE_TO_NAME:
        mapped_name = COUNTRY_CODE_TO_NAME[team.upper()]
        candidates.append(mapped_name)  # Try mapped full name first
        candidates.append(team)          # Then try original (may still help)
    
    # Strategy 2: If input is already a full name, just use it
    else:
        candidates.append(team)  # Try original first
        
        # Check if it's the full name of a country code, then add that too
        for code, name in COUNTRY_CODE_TO_NAME.items():
            if name.lower() == team.lower():
                candidates.append(code)  # Try short code as fallback
                break
    
    # Strategy 3: Try common aliases
    if team in COMMON_NAME_ALIASES:
        candidates.append(COMMON_NAME_ALIASES[team])
    
    # Remove duplicates while preserving order
    seen = set()
    unique_candidates = []
    for c in candidates:
        if c.lower() not in seen:
            unique_candidates.append(c)
            seen.add(c.lower())
    
    return unique_candidates
