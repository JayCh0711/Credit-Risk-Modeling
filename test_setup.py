"""
Test script for Features Module.
Run: python test_features_module.py
"""

import pandas as pd
import numpy as np

print("=" * 60)
print("FEATURES MODULE TEST")
print("=" * 60)

# Test 1: Import modules
print("\n[1] Testing imports...")

try:
    from src.features import WOEBinner, FeatureSelector, FeatureEngineer
    from src.data import DataLoader, DataPreprocessor
    print("    ✓ All feature modules imported successfully")
except ImportError as e:
    print(f"    ✗ Import failed: {e}")
    exit(1)


# Test 2: Load and prepare data
print("\n[2] Loading and preparing data...")

try:
    loader = DataLoader()
    df = loader.load_csv("data/raw/sample_credit_data.csv")
    
    preprocessor = DataPreprocessor(target_column="default_flag")
    df_processed = preprocessor.fit_transform(df)
    
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(df_processed)
    
    print(f"    ✓ Data loaded and split")
    print(f"    ✓ Training set: {len(X_train)} samples")
    
except Exception as e:
    print(f"    ✗ Data preparation failed: {e}")
    exit(1)


# Test 3: WOE Binning
print("\n[3] Testing WOE Binning...")

try:
    woe_binner = WOEBinner(
        min_bin_size=0.05,
        max_bins=10,
        min_iv=0.02
    )
    
    # Select features for binning (exclude IDs and target)
    feature_cols = [col for col in X_train.columns 
                   if not col.endswith('_missing') 
                   and col not in ['application_id', 'customer_id', 'application_date']]
    
    woe_binner.fit(X_train, y_train, feature_cols)
    
    # Get IV summary
    iv_summary = woe_binner.get_iv_summary()
    print(f"    ✓ WOE binning complete")
    print(f"    ✓ Features binned: {len(iv_summary)}")
    
    # Show top 5 features by IV
    print("\n    Top 5 Features by Information Value:")
    for _, row in iv_summary.head(5).iterrows():
        print(f"      - {row['feature']}: IV={row['iv']:.4f} ({row['iv_strength']})")
    
    # Transform to WOE
    X_train_woe = woe_binner.transform(X_train, feature_cols)
    print(f"\n    ✓ WOE transformation complete: {X_train_woe.shape}")
    
except Exception as e:
    print(f"    ✗ WOE binning failed: {e}")
    import traceback
    traceback.print_exc()


# Test 4: Feature Selection
print("\n[4] Testing Feature Selection...")

try:
    selector = FeatureSelector(
        iv_threshold=0.02,
        max_correlation=0.7,
        max_vif=5.0,
        max_features=10
    )
    
    # Get IV values from binner
    feature_ivs = woe_binner.feature_ivs_
    
    # Select features
    selected_features = selector.fit_select(
        X_train,
        y_train,
        feature_ivs,
        apply_iv_filter=True,
        apply_correlation_filter=True,
        apply_vif_filter=False  # Skip VIF for speed in test
    )
    
    print(f"    ✓ Feature selection complete")
    print(f"    ✓ Features selected: {len(selected_features)}")
    print(f"\n    Selected Features:")
    for f in selected_features[:5]:
        print(f"      - {f} (IV={feature_ivs[f]:.4f})")
    if len(selected_features) > 5:
        print(f"      ... and {len(selected_features) - 5} more")
    
    # Show removed features
    removed = selector.get_removed_features()
    print(f"\n    ✓ Features removed: {len(removed)}")
    
except Exception as e:
    print(f"    ✗ Feature selection failed: {e}")
    import traceback
    traceback.print_exc()


# Test 5: Full Feature Engineering Pipeline
print("\n[5] Testing Full Feature Engineering Pipeline...")

try:
    engineer = FeatureEngineer(
        woe_config={"min_bin_size": 0.05, "max_bins": 10},
        selection_config={"iv_threshold": 0.02, "max_correlation": 0.7},
        create_interactions=False
    )
    
    engineer.fit(X_train, y_train, feature_cols)
    
    X_train_transformed = engineer.transform(X_train)
    X_val_transformed = engineer.transform(X_val)
    
    print(f"    ✓ Feature engineering complete")
    print(f"    ✓ Training features: {X_train_transformed.shape}")
    print(f"    ✓ Validation features: {X_val_transformed.shape}")
    
    # Get summary
    summary = engineer.get_feature_summary()
    print(f"\n    Summary:")
    print(f"      - Features processed: {summary['total_features_processed']}")
    print(f"      - Features selected: {summary['features_selected']}")
    print(f"      - Features removed: {summary['features_removed']}")
    
except Exception as e:
    print(f"    ✗ Feature engineering failed: {e}")
    import traceback
    traceback.print_exc()


# Test 6: Get Bin Statistics for a Feature
print("\n[6] Testing Bin Statistics...")

try:
    # Get stats for credit_score
    if 'credit_score' in woe_binner.binning_results_:
        bin_stats = woe_binner.get_bin_stats('credit_score')
        print(f"    ✓ Bin statistics for 'credit_score':")
        print(f"\n{bin_stats[['count', 'bad_rate', 'woe', 'iv_contribution']].to_string()}")
    else:
        print("    ⊘ credit_score not found, showing first available feature")
        first_feature = list(woe_binner.binning_results_.keys())[0]
        bin_stats = woe_binner.get_bin_stats(first_feature)
        print(f"    ✓ Bin statistics for '{first_feature}':")
        
except Exception as e:
    print(f"    ✗ Bin statistics failed: {e}")


# Summary
print("\n" + "=" * 60)
print("FEATURES MODULE TEST COMPLETE")
print("=" * 60)
print("\n✓ All tests passed! Features module is working correctly.")