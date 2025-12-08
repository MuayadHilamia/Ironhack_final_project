-- ---------------------------------------------------------
-- HOW TO IMPORT train.csv AND test.csv USING DATA IMPORT
-- ---------------------------------------------------------
-- 1. In MySQL Workbench, go to:
--       Server  →  Data Import
-- 2. Choose: "Import from Self-Contained File"
-- 3. Select train.csv  or  test.csv
-- 4. Choose the Target Schema: car_insurance
-- 5. Choose the Target Table:
--        → train_data  for train.csv
--        → test_data   for test.csv
-- 6. Make sure "Truncate table before import" is CHECKED if needed
-- 7. Click "Start Import"
--
-- ALTERNATIVE (recommended for CSV):
--   Right-click the table → "Table Data Import Wizard"
--   Select CSV → Workbench auto-detects columns → Import
-- ---------------------------------------------------------

-- ---------------------------------------------------------
-- CREATE DATABASE FOR THE PROJECT
-- ---------------------------------------------------------

CREATE DATABASE IF NOT EXISTS car_insurance;
USE car_insurance;

-- ---------------------------------------------------------
-- TRAIN DATA TABLE SCHEMA
-- ---------------------------------------------------------

DROP TABLE IF EXISTS train_data;

CREATE TABLE train_data (
    policy_id VARCHAR(50),                      
    policy_tenure FLOAT,
    age_of_car FLOAT,
    age_of_policyholder FLOAT,
    area_cluster VARCHAR(100),
    population_density INT,
    make INT,
    segment VARCHAR(50),
    model VARCHAR(100),
    fuel_type VARCHAR(50),
    max_torque VARCHAR(50),
    max_power VARCHAR(50),
    engine_type VARCHAR(50),
    airbags INT,
    is_esc VARCHAR(5),
    is_adjustable_steering VARCHAR(5),
    is_tpms VARCHAR(5),
    is_parking_sensors VARCHAR(5),
    is_parking_camera VARCHAR(5),
    rear_brakes_type VARCHAR(50),
    displacement INT,
    cylinder INT,
    transmission_type VARCHAR(50),
    gear_box INT,
    steering_type VARCHAR(50),
    turning_radius FLOAT,
    length INT,
    width INT,
    height INT,
    gross_weight INT,
    is_front_fog_lights VARCHAR(5),
    is_rear_window_wiper VARCHAR(5),
    is_rear_window_washer VARCHAR(5),
    is_rear_window_defogger VARCHAR(5),
    is_brake_assist VARCHAR(5),
    is_power_door_locks VARCHAR(5),
    is_central_locking VARCHAR(5),
    is_power_steering VARCHAR(5),
    is_driver_seat_height_adjustable VARCHAR(5),
    is_day_night_rear_view_mirror VARCHAR(5),
    is_ecw VARCHAR(5),
    is_speed_alert VARCHAR(5),
    ncap_rating INT,
    is_claim INT                                -- Target variable (0 or 1)
);

-- ---------------------------------------------------------
-- TEST DATA TABLE SCHEMA (NO is_claim COLUMN)
-- ---------------------------------------------------------

DROP TABLE IF EXISTS test_data;

CREATE TABLE test_data (
    policy_id VARCHAR(50),                      
    policy_tenure FLOAT,
    age_of_car FLOAT,
    age_of_policyholder FLOAT,
    area_cluster VARCHAR(100),
    population_density INT,
    make INT,
    segment VARCHAR(50),
    model VARCHAR(100),
    fuel_type VARCHAR(50),
    max_torque VARCHAR(50),
    max_power VARCHAR(50),
    engine_type VARCHAR(50),
    airbags INT,
    is_esc VARCHAR(5),
    is_adjustable_steering VARCHAR(5),
    is_tpms VARCHAR(5),
    is_parking_sensors VARCHAR(5),
    is_parking_camera VARCHAR(5),
    rear_brakes_type VARCHAR(50),
    displacement INT,
    cylinder INT,
    transmission_type VARCHAR(50),
    gear_box INT,
    steering_type VARCHAR(50),
    turning_radius FLOAT,
    length INT,
    width INT,
    height INT,
    gross_weight INT,
    is_front_fog_lights VARCHAR(5),
    is_rear_window_wiper VARCHAR(5),
    is_rear_window_washer VARCHAR(5),
    is_rear_window_defogger VARCHAR(5),
    is_brake_assist VARCHAR(5),
    is_power_door_locks VARCHAR(5),
    is_central_locking VARCHAR(5),
    is_power_steering VARCHAR(5),
    is_driver_seat_height_adjustable VARCHAR(5),
    is_day_night_rear_view_mirror VARCHAR(5),
    is_ecw VARCHAR(5),
    is_speed_alert VARCHAR(5),
    ncap_rating INT
);

-- ---------------------------------------------------------
-- SANITY CHECKS
-- ---------------------------------------------------------

SELECT COUNT(*) AS total_train_rows FROM train_data;
SELECT COUNT(*) AS total_test_rows FROM test_data;

SELECT * FROM train_data ORDER BY RAND() LIMIT 5;
SELECT * FROM test_data ORDER BY RAND() LIMIT 5;