import streamlit as st
import numpy as np
import pandas as pd
import pickle
from urllib.parse import urlparse, parse_qs
import re
import math

# Load trained model and scaler
rf_model = pickle.load(open("rf_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Feature names (must match training order)
feature_names = [
    'NumDots', 'SubdomainLevel', 'PathLevel', 'UrlLength', 'NumDash',
    'NumDashInHostname', 'AtSymbol', 'TildeSymbol', 'NumUnderscore',
    'NumPercent', 'NumQueryComponents', 'NumAmpersand', 'NumHash',
    'NumNumericChars', 'NoHttps', 'RandomString', 'IpAddress',
    'DomainInSubdomains', 'DomainInPaths', 'HttpsInHostname',
    'HostnameLength', 'PathLength', 'QueryLength', 'DoubleSlashInPath',
    'NumSensitiveWords', 'EmbeddedBrandName', 'PctExtHyperlinks',
    'PctExtResourceUrls', 'ExtFavicon', 'InsecureForms',
    'RelativeFormAction', 'ExtFormAction', 'AbnormalFormAction',
    'PctNullSelfRedirectHyperlinks', 'FrequentDomainNameMismatch',
    'FakeLinkInStatusBar', 'RightClickDisabled', 'PopUpWindow',
    'SubmitInfoToEmail', 'IframeOrFrame', 'MissingTitle',
    'ImagesOnlyInForm', 'SubdomainLevelRT', 'UrlLengthRT',
    'PctExtResourceUrlsRT', 'AbnormalExtFormActionR',
    'ExtMetaScriptLinkRT',
    'PctExtNullSelfRedirectHyperlinksRT'
]


def _is_ip(hostname: str) -> int:
    # simple IPv4 check
    if re.match(r"^\d{1,3}(?:\.\d{1,3}){3}$", hostname):
        return 1
    return 0


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [float(s.count(c)) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def extract_features(url: str) -> dict:
    p = urlparse(url)
    hostname = p.hostname or ""
    path = p.path or ""
    query = p.query or ""
    full = url

    labels = hostname.split('.') if hostname else []
    domain = '.'.join(labels[-2:]) if len(labels) >= 2 else hostname

    sensitive_words = [
        'login', 'secure', 'bank', 'update', 'verify', 'account', 'confirm',
        'signin', 'pay', 'paypal', 'ebay', 'amazon'
    ]

    features = {}
    features['NumDots'] = full.count('.')
    features['SubdomainLevel'] = max(0, len(labels) - 2)
    features['PathLevel'] = max(0, path.count('/'))
    features['UrlLength'] = len(full)
    features['NumDash'] = full.count('-')
    features['NumDashInHostname'] = hostname.count('-')
    features['AtSymbol'] = 1 if '@' in full else 0
    features['TildeSymbol'] = 1 if '~' in full else 0
    features['NumUnderscore'] = full.count('_')
    features['NumPercent'] = full.count('%')
    features['NumQueryComponents'] = len(parse_qs(query))
    features['NumAmpersand'] = full.count('&')
    features['NumHash'] = full.count('#')
    features['NumNumericChars'] = sum(c.isdigit() for c in full)
    features['NoHttps'] = 0 if p.scheme == 'https' else 1
    # RandomString heuristic: high entropy path token
    token = max(path.split('/'), key=len) if path else ''
    features['RandomString'] = 1 if (len(token) >= 8 and _entropy(token) > 3.5) else 0
    features['IpAddress'] = _is_ip(hostname)
    features['DomainInSubdomains'] = 1 if domain and domain in hostname.rsplit(domain, 1)[0] else 0
    features['DomainInPaths'] = 1 if domain and domain in path else 0
    features['HttpsInHostname'] = 1 if 'https' in hostname.lower() else 0
    features['HostnameLength'] = len(hostname)
    features['PathLength'] = len(path)
    features['QueryLength'] = len(query)
    features['DoubleSlashInPath'] = 1 if '//' in path else 0
    features['NumSensitiveWords'] = sum(1 for w in sensitive_words if w in full.lower())
    # best-effort placeholders for features that require page content
    features['EmbeddedBrandName'] = 0
    features['PctExtHyperlinks'] = 0.0
    features['PctExtResourceUrls'] = 0.0
    features['ExtFavicon'] = 0
    features['InsecureForms'] = 0
    features['RelativeFormAction'] = 0
    features['ExtFormAction'] = 0
    features['AbnormalFormAction'] = 0
    features['PctNullSelfRedirectHyperlinks'] = 0.0
    features['FrequentDomainNameMismatch'] = 0
    features['FakeLinkInStatusBar'] = 0
    features['RightClickDisabled'] = 0
    features['PopUpWindow'] = 0
    features['SubmitInfoToEmail'] = 0
    features['IframeOrFrame'] = 0
    features['MissingTitle'] = 0
    features['ImagesOnlyInForm'] = 0
    features['SubdomainLevelRT'] = 0
    features['UrlLengthRT'] = 0
    features['PctExtResourceUrlsRT'] = 0
    features['AbnormalExtFormActionR'] = 0
    features['ExtMetaScriptLinkRT'] = 0
    features['PctExtNullSelfRedirectHyperlinksRT'] = 0

    # ensure all feature names present
    for fn in feature_names:
        if fn not in features:
            features[fn] = 0

    return features

# Streamlit UI
st.set_page_config(page_title="URL Safety Detection", layout="centered")
st.title("🔐 URL Safety Detection")

url_input = st.text_input("Paste the URL here")

if st.button("Predict"):
    if url_input.strip() == "":
        st.warning("Please paste a URL.")
    else:
        # Extract features from the provided URL and build input vector
        features = extract_features(url_input)

        columns_with_id = ["id"] + feature_names
        input_data = [0] + [features[fn] for fn in feature_names]
        input_df = pd.DataFrame([input_data], columns=columns_with_id)

        input_scaled = scaler.transform(input_df)
        prediction = rf_model.predict(input_scaled)[0]
        confidence = rf_model.predict_proba(input_scaled).max() * 100

        if prediction == 1:
            st.success("✅ URL STATUS: SAFE")
        else:
            st.error("❌ URL STATUS: PHISHING / UNSAFE")

        st.info(f"Safety Confidence: {confidence:.2f}%")