from booking_predictor import config, schema


def test_raw_input_schema():
    assert schema.RAW_INPUT_COLUMNS == [
        "num_passengers", "sales_channel", "trip_type", "purchase_lead",
        "length_of_stay", "route", "booking_origin", "wants_extra_baggage",
        "wants_preferred_seat", "wants_in_flight_meals", "flight_duration",
    ]
    assert len(schema.RAW_INPUT_COLUMNS) == 11


def test_feature_schema():
    assert schema.FEATURE_COLUMNS == [
        "booking_origin", "route", "flight_duration", "length_of_stay",
        "sales_channel", "purchase_lead", "wants_extra_baggage",
        "wants_preferred_seat", "wants_in_flight_meals", "num_passengers",
        "trip_type_OneWay", "trip_type_RoundTrip",
    ]
    assert len(schema.FEATURE_COLUMNS) == 12


def test_scaling_config_covers_each_column_once():
    scaled = [col for cfg in schema.SCALING_CONFIG.values() for col in cfg["columns"]]
    assert len(scaled) == len(set(scaled))
    assert set(scaled) == {
        "booking_origin", "route", "flight_duration", "length_of_stay",
        "purchase_lead", "sales_channel", "num_passengers",
    }


def test_intent_segment_boundaries():
    threshold, base_rate = 0.19, 0.15
    assert schema.intent_segment(0.50, threshold, base_rate) == "High intent"
    assert schema.intent_segment(0.49, threshold, base_rate) == "Moderate intent"
    assert schema.intent_segment(0.19, threshold, base_rate) == "Moderate intent"
    assert schema.intent_segment(0.18, threshold, base_rate) == "Low intent"
    assert schema.intent_segment(0.15, threshold, base_rate) == "Low intent"
    assert schema.intent_segment(0.14, threshold, base_rate) == "Very low intent"


def test_feature_definitions_cover_inputs_and_target():
    definitions = schema.get_feature_definitions()
    for column in schema.RAW_INPUT_COLUMNS:
        assert column in definitions
        assert definitions[column]["used_by_model"] == "Yes"
    assert definitions[schema.TARGET_COLUMN]["used_by_model"] == "Target"
    assert definitions["flight_hour"]["used_by_model"] == "No"


def test_paths_point_at_existing_source_files():
    assert config.RAW_DATA_PATH.exists()
    assert config.HEADER_IMAGE_PATH.exists()
