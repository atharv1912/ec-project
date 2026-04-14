/*
 * Smart Irrigation System - ESP32 with TensorFlow Lite
 * For Wokwi Simulation: https://wokwi.com/
 * 
 * Hardware:
 * - ESP32 DevKit V1
 * - DHT22 (Temperature & Humidity)
 * - Soil Moisture Sensor (Analog)
 * - Relay Module (for water pump)
 * - OLED Display (optional)
 */

#include <Arduino.h>
#include <DHT.h>

// TensorFlow Lite for Microcontrollers
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Model data (will be generated from Python script)
#include "irrigation_model_data.h"

// Pin Definitions
#define DHT_PIN 15              // DHT22 data pin
#define MOISTURE_PIN 34         // Analog soil moisture sensor
#define RELAY_PIN 25            // Relay for water pump
#define LED_PIN 2               // Built-in LED for status

#define DHT_TYPE DHT22

// Sensor objects
DHT dht(DHT_PIN, DHT_TYPE);

// TensorFlow Lite variables
tflite::ErrorReporter* error_reporter = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Memory allocation for TFLite
constexpr int kTensorArenaSize = 10 * 1024;  // 10KB should be enough
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

// Feature scaling parameters (from training)
// These will be filled from model_metadata.json
const float TEMP_MEAN = 29.5;
const float TEMP_STD = 5.0;
const float HUMIDITY_MEAN = 60.0;
const float HUMIDITY_STD = 15.0;
const float MOISTURE_MEAN = 45.0;
const float MOISTURE_STD = 15.0;

// Soil and crop encoding (configure for your field)
const int SOIL_TYPE_ENCODED = 0;  // 0=Sandy, 1=Loamy, 2=Black, 3=Red, 4=Clayey
const int CROP_TYPE_ENCODED = 0;  // Configure based on your crop

// System state
bool pumpActive = false;
unsigned long lastPredictionTime = 0;
const unsigned long PREDICTION_INTERVAL = 60000;  // Check every 60 seconds (adjust as needed)

// Function prototypes
void setupTFLite();
float readMoisture();
float normalizeFeature(float value, float mean, float std_dev);
float makePrediction(float temp, float humidity, float moisture);
void activatePump(int duration);
void displayStatus(float temp, float humidity, float moisture, float prediction);

void setup() {
  Serial.begin(115200);
  delay(1000);
  
  Serial.println("========================================");
  Serial.println("Smart Irrigation System - ESP32");
  Serial.println("TensorFlow Lite Edge AI");
  Serial.println("========================================\n");
  
  // Initialize pins
  pinMode(RELAY_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(RELAY_PIN, LOW);  // Pump off
  digitalWrite(LED_PIN, LOW);
  
  // Initialize DHT sensor
  dht.begin();
  Serial.println("✓ DHT22 sensor initialized");
  
  // Initialize TensorFlow Lite
  setupTFLite();
  
  Serial.println("\n✓ System ready!");
  Serial.println("Starting irrigation monitoring...\n");
}

void loop() {
  unsigned long currentTime = millis();
  
  // Run prediction at regular intervals
  if (currentTime - lastPredictionTime >= PREDICTION_INTERVAL) {
    lastPredictionTime = currentTime;
    
    Serial.println("========================================");
    Serial.println("IRRIGATION CYCLE");
    Serial.println("========================================");
    
    // Read sensors
    float temperature = dht.readTemperature();
    float humidity = dht.readHumidity();
    float moisture = readMoisture();
    
    // Check sensor validity
    if (isnan(temperature) || isnan(humidity)) {
      Serial.println("✗ Failed to read from DHT sensor!");
      return;
    }
    
    Serial.println("\n📊 Sensor Readings:");
    Serial.printf("   Temperature: %.1f°C\n", temperature);
    Serial.printf("   Humidity: %.1f%%\n", humidity);
    Serial.printf("   Soil Moisture: %.1f%%\n", moisture);
    
    // Make prediction
    float confidence = makePrediction(temperature, humidity, moisture);
    
    Serial.println("\n🤖 AI Decision:");
    Serial.printf("   Irrigation Confidence: %.1f%%\n", confidence * 100);
    
    bool needsIrrigation = confidence > 0.5;
    
    if (needsIrrigation) {
      // Determine irrigation duration based on confidence
      int duration;
      String recommendation;
      
      if (confidence > 0.8) {
        duration = 60;  // 60 seconds
        recommendation = "URGENT: Irrigation strongly recommended";
      } else if (confidence > 0.65) {
        duration = 30;  // 30 seconds
        recommendation = "Irrigation recommended";
      } else {
        duration = 15;  // 15 seconds
        recommendation = "Irrigation suggested (monitor closely)";
      }
      
      Serial.printf("   Decision: %s\n", recommendation.c_str());
      activatePump(duration);
      
    } else {
      String recommendation;
      if (confidence < 0.2) {
        recommendation = "CAUTION: Soil may be overwatered";
      } else if (confidence < 0.35) {
        recommendation = "No irrigation needed";
      } else {
        recommendation = "Borderline - check soil manually";
      }
      
      Serial.printf("   Decision: %s\n", recommendation.c_str());
      Serial.println("   ✓ No irrigation required");
    }
    
    Serial.println("========================================\n");
    
    // Display on OLED (if connected)
    displayStatus(temperature, humidity, moisture, confidence);
  }
  
  // Blink LED to show system is alive
  digitalWrite(LED_PIN, (millis() / 1000) % 2);
  
  delay(100);
}

void setupTFLite() {
  Serial.println("\nInitializing TensorFlow Lite...");
  
  // Set up error reporting
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;
  
  // Load model
  model = tflite::GetModel(irrigation_model_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("✗ Model version mismatch! Expected %d, got %d\n",
                  TFLITE_SCHEMA_VERSION, model->version());
    while (1);
  }
  Serial.println("✓ Model loaded successfully");
  
  // Set up resolver
  static tflite::AllOpsResolver resolver;
  
  // Build interpreter
  static tflite::MicroInterpreter static_interpreter(
    model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;
  
  // Allocate tensors
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    Serial.println("✗ Tensor allocation failed!");
    while (1);
  }
  Serial.println("✓ Tensors allocated");
  
  // Get input and output tensors
  input = interpreter->input(0);
  output = interpreter->output(0);
  
  Serial.printf("✓ Input shape: [%d]\n", input->dims->data[1]);
  Serial.printf("✓ Output shape: [%d]\n", output->dims->data[1]);
  
  // Print memory usage
  size_t used_bytes = interpreter->arena_used_bytes();
  Serial.printf("✓ Arena used: %d / %d bytes (%.1f%%)\n",
                used_bytes, kTensorArenaSize,
                (used_bytes * 100.0) / kTensorArenaSize);
}

float readMoisture() {
  // Read analog moisture sensor (0-4095 on ESP32)
  // Lower value = more moisture
  int rawValue = analogRead(MOISTURE_PIN);
  
  // Convert to percentage (0-100%)
  // Calibrate these values for your sensor:
  const int DRY_VALUE = 3500;    // Sensor reading when dry
  const int WET_VALUE = 1500;    // Sensor reading when wet
  
  float moisture = 100.0 - ((rawValue - WET_VALUE) * 100.0 / (DRY_VALUE - WET_VALUE));
  
  // Clamp to 0-100%
  moisture = constrain(moisture, 0.0, 100.0);
  
  return moisture;
}

float normalizeFeature(float value, float mean, float std_dev) {
  // Z-score normalization (same as sklearn StandardScaler)
  return (value - mean) / std_dev;
}

float makePrediction(float temp, float humidity, float moisture) {
  // Normalize features
  float temp_norm = normalizeFeature(temp, TEMP_MEAN, TEMP_STD);
  float humidity_norm = normalizeFeature(humidity, HUMIDITY_MEAN, HUMIDITY_STD);
  float moisture_norm = normalizeFeature(moisture, MOISTURE_MEAN, MOISTURE_STD);
  
  // Prepare input tensor
  // Input order: [Temperature, Humidity, Moisture, Soil_Type, Crop_Type]
  input->data.f[0] = temp_norm;
  input->data.f[1] = humidity_norm;
  input->data.f[2] = moisture_norm;
  input->data.f[3] = SOIL_TYPE_ENCODED;
  input->data.f[4] = CROP_TYPE_ENCODED;
  
  // Run inference
  TfLiteStatus invoke_status = interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    Serial.println("✗ Inference failed!");
    return 0.0;
  }
  
  // Get output (sigmoid activation, so output is 0-1 probability)
  float confidence = output->data.f[0];
  
  return confidence;
}

void activatePump(int duration) {
  Serial.printf("\n💧 Activating water pump for %d seconds...\n", duration);
  
  digitalWrite(RELAY_PIN, HIGH);
  digitalWrite(LED_PIN, HIGH);
  pumpActive = true;
  
  // Pump runs for specified duration
  unsigned long startTime = millis();
  while (millis() - startTime < duration * 1000) {
    // Blink LED while pumping
    digitalWrite(LED_PIN, (millis() / 250) % 2);
    delay(100);
  }
  
  digitalWrite(RELAY_PIN, LOW);
  digitalWrite(LED_PIN, LOW);
  pumpActive = false;
  
  Serial.println("✓ Irrigation complete\n");
}

void displayStatus(float temp, float humidity, float moisture, float prediction) {
  // This function would update an OLED display if connected
  // For now, we just print to serial
  
  // You can add Adafruit SSD1306 OLED code here
  // Example:
  // display.clearDisplay();
  // display.setCursor(0,0);
  // display.printf("Temp: %.1fC\n", temp);
  // display.printf("Humid: %.1f%%\n", humidity);
  // display.printf("Moist: %.1f%%\n", moisture);
  // display.printf("AI: %.0f%%\n", prediction * 100);
  // display.display();
}