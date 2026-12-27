#include "wokwi-api.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define VL53L5CX_I2C_ADDR 0x29 // 7-bit I2C Address (0x52 / 0x53)
#define NUM_ZONES 64           // 8x8 zones
#define BUFFER_SIZE (NUM_ZONES * 2) // 128 bytes (uint16_t each)

typedef struct {
  i2c_dev_t i2c;
  uint8_t buffer[BUFFER_SIZE];
  uint32_t read_idx;
  uint16_t base_dist_mm;
} chip_state_t;

// Generate 8x8 simulated distance matrix facing a flat plane/wall
static void update_distance_matrix(chip_state_t *chip) {
  for (int row = 0; row < 8; row++) {
    for (int col = 0; col < 8; col++) {
      int zone_idx = (row * 8) + col;
      
      // Calculate angular offset from optical center (-22.5 to +22.5 deg)
      float angle_x = ((float)col - 3.5f) * (45.0f / 8.0f) * (3.14159f / 180.0f);
      float angle_y = ((float)row - 3.5f) * (45.0f / 8.0f) * (3.14159f / 180.0f);
      
      // Geometric distance to flat surface: d = d_center / (cos(ax) * cos(ay))
      float cos_factor = cosf(angle_x) * cosf(angle_y);
      if (cos_factor <= 0.1f) cos_factor = 1.0f;
      uint16_t zone_dist = (uint16_t)(chip->base_dist_mm / cos_factor);
      
      // Store Little-Endian uint16
      chip->buffer[zone_idx * 2]     = (uint8_t)(zone_dist & 0xFF);
      chip->buffer[zone_idx * 2 + 1] = (uint8_t)((zone_dist >> 8) & 0xFF);
    }
  }
}

static bool on_i2c_connect(void *user_data, uint32_t address, bool read) {
  chip_state_t *chip = (chip_state_t *)user_data;
  printf("[CHIP] I2C Connect received: address=0x%02X, read=%d\n", address, read);
  chip->read_idx = 0;
  if (read) {
    update_distance_matrix(chip);
  }
  return true; // ACK
}

static uint8_t on_i2c_read(void *user_data) {
  chip_state_t *chip = (chip_state_t *)user_data;
  if (chip->read_idx < BUFFER_SIZE) {
    return chip->buffer[chip->read_idx++];
  }
  return 0xFF;
}

static bool on_i2c_write(void *user_data, uint8_t data) {
  return true; // ACK
}

static void on_i2c_disconnect(void *user_data) {
  chip_state_t *chip = (chip_state_t *)user_data;
  chip->read_idx = 0;
}

void chip_init(void) {
  chip_state_t *chip = malloc(sizeof(chip_state_t));
  chip->read_idx = 0;
  chip->base_dist_mm = 2250; // Wall at 2.25 meters
  update_distance_matrix(chip);

  const i2c_config_t i2c_config = {
    .user_data = chip,
    .address = VL53L5CX_I2C_ADDR,
    .scl = pin_init("SCL", INPUT_PULLUP),
    .sda = pin_init("SDA", INPUT_PULLUP),
    .connect = on_i2c_connect,
    .read = on_i2c_read,
    .write = on_i2c_write,
    .disconnect = on_i2c_disconnect,
  };
  chip->i2c = i2c_init(&i2c_config);
  printf("[CHIP] VL53L5CX Custom Chip Initialized (I2C addr: 0x%02X)\n", VL53L5CX_I2C_ADDR);
}
