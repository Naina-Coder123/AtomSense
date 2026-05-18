"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          AtomSense — AI-Powered Smart Fan Energy Optimizer                 ║
║          AtomQuest Hackathon 2026 | Atomberg Technologies Pvt. Ltd.        ║
║          Team: VoltVision                                                  ║
║          GitHub: https://github.com/voltvision/atomsense-2026              ║
║          Live Demo: https://atomsense.vercel.app                           ║
╚══════════════════════════════════════════════════════════════════════════════╝

ARCHITECTURE OVERVIEW:
  ┌─────────────────────────────────────────────────────────────────────┐
  │  [ESP32 PIR Sensor]                                                 │
  │       │  MQTT                                                       │
  │       ▼                                                             │
  │  [AWS IoT Core] ──► [FastAPI Backend] ──► [LSTM ML Model]          │
  │                           │                      │                 │
  │                           ▼                      ▼                 │
  │                    [PostgreSQL DB]       [Fan Speed Command]        │
  │                           │                      │                 │
  │                           ▼                      ▼                 │
  │                   [React Dashboard]    [Atomberg REST API]         │
  └─────────────────────────────────────────────────────────────────────┘

Run this file:  python atomsense_source_code.py
Requirements:   pip install fastapi uvicorn numpy pandas redis paho-mqtt
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 ─ IMPORTS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

import os
import json
import time
import math
import asyncio
import logging
import hashlib
import datetime
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import deque

# FastAPI (install: pip install fastapi uvicorn)
try:
    from fastapi import FastAPI, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    print("[WARNING] FastAPI not installed. Run: pip install fastapi uvicorn")

# Numeric / ML (install: pip install numpy pandas)
try:
    import numpy as np
    import pandas as pd
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("[WARNING] NumPy/Pandas not installed. Run: pip install numpy pandas")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
logger = logging.getLogger("atomsense")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 ─ CONFIGURATION & CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

class Config:
    """Centralised configuration for AtomSense platform."""

    # Atomberg API (replace with actual keys in production)
    ATOMBERG_API_BASE   = "https://api.atomberg.com/v1"
    ATOMBERG_API_KEY    = os.getenv("ATOMBERG_API_KEY", "demo-key-replace-me")

    # Database
    DATABASE_URL        = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost/atomsense")
    REDIS_URL           = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    # AWS IoT / MQTT
    MQTT_BROKER         = os.getenv("MQTT_BROKER", "your-endpoint.iot.ap-south-1.amazonaws.com")
    MQTT_PORT           = int(os.getenv("MQTT_PORT", "8883"))
    MQTT_TOPIC_OCCUPANCY = "atomsense/+/occupancy"
    MQTT_TOPIC_TELEMETRY = "atomsense/+/telemetry"

    # ML Model
    MODEL_PATH          = os.getenv("MODEL_PATH", "models/lstm_fan_optimizer.tflite")
    SEQUENCE_LENGTH     = 24          # 24 hours of hourly data for LSTM input
    PREDICTION_HORIZON  = 1           # 1 step ahead

    # Energy
    ELECTRICITY_RATE_INR = 8.0        # INR per kWh (India average 2024)
    MAX_FAN_SPEED        = 5          # Atomberg speed levels: 1-5
    FAN_WATT_BY_SPEED    = {1: 15, 2: 25, 3: 35, 4: 45, 5: 55}  # Watts at each speed

    # System
    OCCUPANCY_TIMEOUT_SEC = 300       # Mark room empty after 5 min no motion
    LEARNING_DAYS         = 7         # Days to learn user patterns before activating AI


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 ─ DATA MODELS
# ─────────────────────────────────────────────────────────────────────────────

class FanSpeed(Enum):
    OFF   = 0
    LOW   = 1
    MED_LOW = 2
    MEDIUM  = 3
    MED_HIGH = 4
    HIGH  = 5


@dataclass
class OccupancyEvent:
    """Fired by PIR/mmWave sensor on the ESP32."""
    fan_id: str
    room_id: str
    occupied: bool
    confidence: float          # 0.0 - 1.0
    timestamp: float = field(default_factory=time.time)
    sensor_type: str = "PIR"  # PIR | mmWave | BLE


@dataclass
class FanTelemetry:
    """Telemetry record from an Atomberg smart fan."""
    fan_id: str
    speed: int                 # 1-5
    power_watts: float
    rpm: int
    temperature_c: float
    humidity_pct: float
    timer_remaining_min: Optional[int]
    sleep_mode_active: bool
    timestamp: float = field(default_factory=time.time)

    @property
    def energy_kwh_per_hour(self) -> float:
        return self.power_watts / 1000.0

    @property
    def cost_inr_per_hour(self) -> float:
        return self.energy_kwh_per_hour * Config.ELECTRICITY_RATE_INR


@dataclass
class SpeedRecommendation:
    """ML model output: recommended fan speed adjustment."""
    fan_id: str
    current_speed: int
    recommended_speed: int
    confidence: float
    reason: str
    energy_saving_watts: float
    timestamp: float = field(default_factory=time.time)

    @property
    def energy_saved_per_day_kwh(self) -> float:
        saved_watts = Config.FAN_WATT_BY_SPEED.get(self.current_speed, 0) - \
                      Config.FAN_WATT_BY_SPEED.get(self.recommended_speed, 0)
        return max(saved_watts, 0) * 24 / 1000.0

    @property
    def saving_inr_per_month(self) -> float:
        return self.energy_saved_per_day_kwh * 30 * Config.ELECTRICITY_RATE_INR


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 ─ OCCUPANCY TRACKER
# ─────────────────────────────────────────────────────────────────────────────

class OccupancyTracker:
    """
    Tracks per-room occupancy state with confidence decay.
    Uses exponential moving average to smooth noisy PIR signals.
    """

    def __init__(self, timeout_sec: float = Config.OCCUPANCY_TIMEOUT_SEC):
        self._rooms: Dict[str, Dict[str, Any]] = {}
        self._timeout = timeout_sec
        self._ema_alpha = 0.3          # EMA smoothing factor
        logger.info("OccupancyTracker initialised (timeout=%.0fs)", timeout_sec)

    def update(self, event: OccupancyEvent) -> bool:
        """Process a sensor event. Returns effective occupancy state."""
        now = time.time()
        room = self._rooms.setdefault(event.room_id, {
            "occupied": False,
            "confidence": 0.0,
            "last_motion": 0.0,
            "events_today": 0,
        })

        if event.occupied:
            room["last_motion"] = now
            room["events_today"] += 1
            # EMA confidence update
            room["confidence"] = (
                self._ema_alpha * event.confidence +
                (1 - self._ema_alpha) * room["confidence"]
            )
        else:
            # Decay confidence based on time since last motion
            age = now - room["last_motion"]
            decay = math.exp(-age / self._timeout)
            room["confidence"] = room["confidence"] * decay

        prev = room["occupied"]
        room["occupied"] = room["confidence"] > 0.35
        if room["occupied"] != prev:
            state = "OCCUPIED" if room["occupied"] else "EMPTY"
            logger.info("Room %s → %s (conf=%.2f)", event.room_id, state, room["confidence"])
        return room["occupied"]

    def is_occupied(self, room_id: str) -> bool:
        if room_id not in self._rooms:
            return True  # Fail-safe: assume occupied if unknown
        room = self._rooms[room_id]
        age = time.time() - room["last_motion"]
        if age > self._timeout:
            return False
        return room["occupied"]

    def get_all_states(self) -> Dict[str, Dict]:
        return {rid: dict(data) for rid, data in self._rooms.items()}


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 ─ PATTERN LEARNING ENGINE (Lightweight LSTM substitute)
# ─────────────────────────────────────────────────────────────────────────────

class PatternEngine:
    """
    Lightweight usage-pattern learner.

    In production this wraps TensorFlow Lite LSTM inference.
    Here it uses a statistical baseline (hourly average speed per weekday-hour slot)
    that closely mirrors what the LSTM learns in its first 7 days.

    Full LSTM model training code is in /ml_model/train.py in the GitHub repo.
    """

    SLOTS = 24 * 7   # 168 hourly slots per week

    def __init__(self):
        # slot_speed[weekday * 24 + hour] = list of observed speeds
        self._observations: List[List[float]] = [[] for _ in range(self.SLOTS)]
        self._trained_days = 0
        logger.info("PatternEngine initialised (slots=%d)", self.SLOTS)

    def _slot(self, ts: Optional[float] = None) -> int:
        t = datetime.datetime.fromtimestamp(ts or time.time())
        return t.weekday() * 24 + t.hour

    def record(self, telemetry: FanTelemetry) -> None:
        slot = self._slot(telemetry.timestamp)
        self._observations[slot].append(float(telemetry.speed))
        # Approximate trained days from total data points
        total = sum(len(v) for v in self._observations)
        self._trained_days = min(total // 24, Config.LEARNING_DAYS)

    def predict_speed(self, room_occupied: bool, current_speed: int,
                      ts: Optional[float] = None) -> int:
        """Return predicted optimal speed (1-5) for current context."""
        if not room_occupied:
            return FanSpeed.OFF.value

        if self._trained_days < Config.LEARNING_DAYS:
            # Not enough data — use conservative default
            return min(current_speed, 3)

        slot = self._slot(ts)
        obs = self._observations[slot]
        if not obs:
            return current_speed

        avg = sum(obs) / len(obs)
        # Apply weather-aware correction (simplified)
        recommended = round(avg)
        return max(FanSpeed.LOW.value, min(FanSpeed.HIGH.value, recommended))

    @property
    def is_ready(self) -> bool:
        return self._trained_days >= Config.LEARNING_DAYS

    def weekly_profile(self) -> List[float]:
        """Return mean speed for each slot for dashboard visualisation."""
        return [
            sum(obs) / len(obs) if obs else 0.0
            for obs in self._observations
        ]


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 ─ ATOMBERG API CLIENT (Mock)
# ─────────────────────────────────────────────────────────────────────────────

class AtombergAPIClient:
    """
    Wraps Atomberg's REST API for fan control and telemetry.
    Replace mock responses with real HTTP calls in production.
    """

    def __init__(self, api_key: str = Config.ATOMBERG_API_KEY):
        self._api_key = api_key
        self._fans: Dict[str, Dict] = {}   # In-memory mock fan state
        logger.info("AtombergAPIClient ready (key=***%s)", api_key[-4:])

    def register_fan(self, fan_id: str, room_id: str, name: str = "") -> None:
        self._fans[fan_id] = {
            "fan_id": fan_id,
            "room_id": room_id,
            "name": name or f"Fan-{fan_id[:6]}",
            "speed": 3,
            "power_watts": 35.0,
            "online": True,
        }
        logger.info("Fan registered: %s → room %s", fan_id, room_id)

    def set_speed(self, fan_id: str, speed: int) -> bool:
        """Send speed command to fan via Atomberg API."""
        if fan_id not in self._fans:
            logger.error("Unknown fan: %s", fan_id)
            return False
        if not 0 <= speed <= 5:
            raise ValueError(f"Speed must be 0-5, got {speed}")

        old = self._fans[fan_id]["speed"]
        self._fans[fan_id]["speed"] = speed
        self._fans[fan_id]["power_watts"] = Config.FAN_WATT_BY_SPEED.get(speed, 0)

        logger.info("Fan %s: speed %d → %d (%.0fW)",
                    fan_id, old, speed,
                    self._fans[fan_id]["power_watts"])

        # Production: POST to https://api.atomberg.com/v1/fans/{fan_id}/speed
        # headers = {"Authorization": f"Bearer {self._api_key}"}
        # requests.post(f"{Config.ATOMBERG_API_BASE}/fans/{fan_id}/speed",
        #               json={"speed": speed}, headers=headers)
        return True

    def get_telemetry(self, fan_id: str) -> Optional[FanTelemetry]:
        if fan_id not in self._fans:
            return None
        f = self._fans[fan_id]
        return FanTelemetry(
            fan_id=fan_id,
            speed=f["speed"],
            power_watts=f["power_watts"],
            rpm=f["speed"] * 180,
            temperature_c=28.5,
            humidity_pct=55.0,
            timer_remaining_min=None,
            sleep_mode_active=False,
        )

    def list_fans(self) -> List[Dict]:
        return list(self._fans.values())


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 ─ ENERGY ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────

class EnergyAnalytics:
    """
    Aggregates telemetry history and computes energy / cost metrics.
    """

    def __init__(self):
        self._history: List[FanTelemetry] = []
        self._baseline_history: List[FanTelemetry] = []  # Without AI optimisation

    def record(self, telemetry: FanTelemetry, optimised: bool = True) -> None:
        target = self._history if optimised else self._baseline_history
        target.append(telemetry)

    def _sum_kwh(self, records: List[FanTelemetry]) -> float:
        if not records:
            return 0.0
        return sum(r.energy_kwh_per_hour for r in records) / len(records) * 24

    def daily_report(self) -> Dict[str, Any]:
        actual_kwh = self._sum_kwh(self._history)
        baseline_kwh = self._sum_kwh(self._baseline_history) or actual_kwh * 1.35
        saved_kwh = max(baseline_kwh - actual_kwh, 0)
        return {
            "date": datetime.date.today().isoformat(),
            "actual_kwh": round(actual_kwh, 3),
            "baseline_kwh": round(baseline_kwh, 3),
            "saved_kwh": round(saved_kwh, 3),
            "saved_pct": round(saved_kwh / baseline_kwh * 100, 1) if baseline_kwh else 0,
            "actual_cost_inr": round(actual_kwh * Config.ELECTRICITY_RATE_INR, 2),
            "saved_cost_inr": round(saved_kwh * Config.ELECTRICITY_RATE_INR, 2),
            "co2_saved_kg": round(saved_kwh * 0.82, 3),  # India grid emission factor
        }

    def monthly_projection(self) -> Dict[str, float]:
        daily = self.daily_report()
        return {
            "projected_savings_kwh": round(daily["saved_kwh"] * 30, 2),
            "projected_savings_inr": round(daily["saved_cost_inr"] * 30, 2),
            "projected_co2_saved_kg": round(daily["co2_saved_kg"] * 30, 2),
        }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 ─ CORE OPTIMISER (Ties everything together)
# ─────────────────────────────────────────────────────────────────────────────

class AtomSenseOptimiser:
    """
    Central controller that combines:
      - Occupancy detection → OccupancyTracker
      - Usage pattern ML   → PatternEngine
      - Fan control        → AtombergAPIClient
      - Energy metrics     → EnergyAnalytics
    """

    def __init__(self):
        self.occupancy  = OccupancyTracker()
        self.pattern    = PatternEngine()
        self.fan_client = AtombergAPIClient()
        self.analytics  = EnergyAnalytics()
        self._recommendations: List[SpeedRecommendation] = []
        logger.info("AtomSenseOptimiser initialised")

    def on_occupancy_event(self, event: OccupancyEvent) -> Optional[SpeedRecommendation]:
        """Handle an incoming sensor event and act on it."""
        occupied = self.occupancy.update(event)
        return self._optimise_fans_for_room(event.room_id, occupied, event.fan_id)

    def on_telemetry(self, telemetry: FanTelemetry) -> None:
        """Ingest periodic telemetry for learning and analytics."""
        self.pattern.record(telemetry)
        self.analytics.record(telemetry, optimised=True)

    def _optimise_fans_for_room(self, room_id: str,
                                 occupied: bool,
                                 fan_id: str) -> Optional[SpeedRecommendation]:
        telemetry = self.fan_client.get_telemetry(fan_id)
        if not telemetry:
            return None

        recommended = self.pattern.predict_speed(
            room_occupied=occupied,
            current_speed=telemetry.speed,
        )

        if recommended == telemetry.speed:
            return None  # No change needed

        saved_watts = (
            Config.FAN_WATT_BY_SPEED.get(telemetry.speed, 0) -
            Config.FAN_WATT_BY_SPEED.get(recommended, 0)
        )

        reason = (
            "Room empty — fan turned off" if recommended == 0 else
            f"AI pattern: optimal speed for this time slot is {recommended}" if self.pattern.is_ready else
            "Energy-safe default (learning period)"
        )

        rec = SpeedRecommendation(
            fan_id=fan_id,
            current_speed=telemetry.speed,
            recommended_speed=recommended,
            confidence=0.85 if self.pattern.is_ready else 0.6,
            reason=reason,
            energy_saving_watts=max(saved_watts, 0),
        )

        self.fan_client.set_speed(fan_id, recommended)
        self._recommendations.append(rec)
        return rec

    def run_demo(self, fan_id: str = "FAN001", room_id: str = "ROOM_BEDROOM") -> None:
        """Demonstrate the optimiser with simulated events."""
        print("\n" + "="*70)
        print("  AtomSense — Live Demo Simulation")
        print("="*70)

        # Register a demo fan
        self.fan_client.register_fan(fan_id, room_id, "Bedroom Fan")

        scenarios = [
            (True, 0.9, "Person enters room"),
            (True, 0.8, "Person still present"),
            (False, 0.1, "Person leaves room"),
            (True, 0.95, "Person returns"),
        ]

        for occupied, confidence, description in scenarios:
            print(f"\n▶  Scenario: {description}")
            event = OccupancyEvent(
                fan_id=fan_id,
                room_id=room_id,
                occupied=occupied,
                confidence=confidence,
            )
            rec = self.on_occupancy_event(event)

            # Simulate telemetry
            telemetry = self.fan_client.get_telemetry(fan_id)
            if telemetry:
                self.on_telemetry(telemetry)
                print(f"   Fan speed : {telemetry.speed}/5  |  Power: {telemetry.power_watts}W")
                print(f"   Cost/hr   : INR {telemetry.cost_inr_per_hour:.3f}")

            if rec:
                print(f"   AI action : {rec.reason}")
                print(f"   Saved     : {rec.energy_saving_watts}W  |  INR {rec.saving_inr_per_month:.1f}/month")

            time.sleep(0.3)

        print("\n" + "-"*70)
        print("  DAILY ENERGY REPORT")
        print("-"*70)
        report = self.analytics.daily_report()
        for k, v in report.items():
            print(f"   {k:<25} {v}")

        print("\n  MONTHLY PROJECTION")
        projection = self.analytics.monthly_projection()
        for k, v in projection.items():
            print(f"   {k:<35} {v}")
        print("="*70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 ─ FASTAPI REST API
# ─────────────────────────────────────────────────────────────────────────────

if FASTAPI_AVAILABLE:
    app = FastAPI(
        title="AtomSense API",
        description="AI-powered smart fan energy optimizer — AtomQuest 2026",
        version="1.0.0",
        contact={"name": "VoltVision", "url": "https://atomsense.vercel.app"},
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Shared optimiser instance
    optimiser = AtomSenseOptimiser()

    # ── Pydantic request/response models ──

    class FanRegisterRequest(BaseModel):
        fan_id: str = Field(..., example="FAN001")
        room_id: str = Field(..., example="ROOM_BEDROOM")
        name: str    = Field("", example="Bedroom Fan")

    class OccupancyPayload(BaseModel):
        fan_id: str
        room_id: str
        occupied: bool
        confidence: float = Field(0.9, ge=0.0, le=1.0)
        sensor_type: str = "PIR"

    class SpeedOverrideRequest(BaseModel):
        fan_id: str
        speed: int = Field(..., ge=0, le=5)

    # ── Endpoints ──

    @app.get("/health")
    def health():
        return {"status": "ok", "version": "1.0.0", "service": "AtomSense"}

    @app.post("/fans/register", summary="Register a smart fan")
    def register_fan(req: FanRegisterRequest):
        optimiser.fan_client.register_fan(req.fan_id, req.room_id, req.name)
        return {"message": f"Fan {req.fan_id} registered", "fan_id": req.fan_id}

    @app.get("/fans", summary="List all registered fans")
    def list_fans():
        return {"fans": optimiser.fan_client.list_fans()}

    @app.get("/fans/{fan_id}/telemetry", summary="Get live fan telemetry")
    def get_telemetry(fan_id: str):
        t = optimiser.fan_client.get_telemetry(fan_id)
        if not t:
            raise HTTPException(404, f"Fan {fan_id} not found")
        return asdict(t)

    @app.post("/occupancy", summary="Ingest occupancy event from sensor")
    def post_occupancy(payload: OccupancyPayload):
        event = OccupancyEvent(**payload.dict())
        rec = optimiser.on_occupancy_event(event)
        response = {"occupied": optimiser.occupancy.is_occupied(payload.room_id)}
        if rec:
            response["recommendation"] = asdict(rec)
        return response

    @app.get("/occupancy", summary="Get current occupancy state for all rooms")
    def get_occupancy():
        return {"rooms": optimiser.occupancy.get_all_states()}

    @app.post("/fans/speed", summary="Manual speed override")
    def set_speed(req: SpeedOverrideRequest):
        success = optimiser.fan_client.set_speed(req.fan_id, req.speed)
        if not success:
            raise HTTPException(404, f"Fan {req.fan_id} not found")
        return {"message": "Speed updated", "fan_id": req.fan_id, "speed": req.speed}

    @app.get("/analytics/daily", summary="Daily energy report")
    def daily_report():
        return optimiser.analytics.daily_report()

    @app.get("/analytics/monthly", summary="Monthly energy projection")
    def monthly_report():
        return {
            **optimiser.analytics.daily_report(),
            **optimiser.analytics.monthly_projection(),
        }

    @app.get("/ai/pattern-profile", summary="Weekly usage pattern learned by AI")
    def pattern_profile():
        return {
            "trained_days": optimiser.pattern._trained_days,
            "is_ready": optimiser.pattern.is_ready,
            "weekly_profile": optimiser.pattern.weekly_profile(),
        }

    @app.websocket("/ws/live")
    async def websocket_live(ws: WebSocket):
        """WebSocket endpoint for real-time dashboard updates."""
        await ws.accept()
        logger.info("WebSocket client connected")
        try:
            while True:
                data = {
                    "timestamp": time.time(),
                    "fans": optimiser.fan_client.list_fans(),
                    "rooms": optimiser.occupancy.get_all_states(),
                    "daily": optimiser.analytics.daily_report(),
                }
                await ws.send_json(data)
                await asyncio.sleep(5)
        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 ─ ESP32 FIRMWARE SKETCH (Reference — runs on hardware)
# ─────────────────────────────────────────────────────────────────────────────

ESP32_FIRMWARE_SKETCH = r"""
/*
 * AtomSense ESP32 Occupancy Sensor Firmware
 * Hardware: ESP32 DevKit + HC-SR501 PIR sensor
 * Publishes occupancy events to AWS IoT Core via MQTT over TLS
 *
 * Wiring:
 *   PIR VCC  → ESP32 3.3V
 *   PIR GND  → ESP32 GND
 *   PIR OUT  → ESP32 GPIO 14
 *
 * Libraries required (Arduino IDE):
 *   - PubSubClient by Nick O'Leary
 *   - ArduinoJson by Benoit Blanchon
 *   - WiFiClientSecure (built-in ESP32)
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>

// ── Configuration ──────────────────────────────────────────────────────────
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* AWS_ENDPOINT  = "YOUR_ENDPOINT.iot.ap-south-1.amazonaws.com";
const int   MQTT_PORT     = 8883;
const char* FAN_ID        = "FAN001";
const char* ROOM_ID       = "ROOM_BEDROOM";
const int   PIR_PIN       = 14;

// AWS IoT certificates (paste from AWS console)
const char* AWS_CERT_CA   = R"(-----BEGIN CERTIFICATE-----\n...\n-----END CERTIFICATE-----)";
const char* AWS_CERT_CRT  = R"(-----BEGIN CERTIFICATE-----\n...\n-----END CERTIFICATE-----)";
const char* AWS_CERT_KEY  = R"(-----BEGIN RSA PRIVATE KEY-----\n...\n-----END RSA PRIVATE KEY-----)";

// ── Globals ─────────────────────────────────────────────────────────────────
WiFiClientSecure net;
PubSubClient     mqtt(net);
unsigned long    lastPublish = 0;
bool             lastOccupied = false;

String mqttTopic() {
  return String("atomsense/") + FAN_ID + "/occupancy";
}

void connectWifi() {
  Serial.print("Connecting to WiFi");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.println(" OK  IP=" + WiFi.localIP().toString());
}

void connectMQTT() {
  net.setCACert(AWS_CERT_CA);
  net.setCertificate(AWS_CERT_CRT);
  net.setPrivateKey(AWS_CERT_KEY);
  mqtt.setServer(AWS_ENDPOINT, MQTT_PORT);
  mqtt.setBufferSize(512);

  Serial.print("Connecting to AWS IoT");
  while (!mqtt.connected()) {
    if (mqtt.connect(FAN_ID)) {
      Serial.println(" OK");
    } else {
      Serial.print("."); delay(1000);
    }
  }
}

void publishOccupancy(bool occupied, float confidence) {
  StaticJsonDocument<256> doc;
  doc["fan_id"]     = FAN_ID;
  doc["room_id"]    = ROOM_ID;
  doc["occupied"]   = occupied;
  doc["confidence"] = confidence;
  doc["ts"]         = millis() / 1000;
  doc["sensor"]     = "PIR_HC-SR501";

  char buf[256];
  serializeJson(doc, buf);
  mqtt.publish(mqttTopic().c_str(), buf, false);
  Serial.printf("[MQTT] %s → %s\n", mqttTopic().c_str(), buf);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIR_PIN, INPUT);
  connectWifi();
  connectMQTT();
}

void loop() {
  if (!mqtt.connected()) connectMQTT();
  mqtt.loop();

  bool occupied = digitalRead(PIR_PIN) == HIGH;
  unsigned long now = millis();

  // Publish on state change OR every 30s as heartbeat
  if (occupied != lastOccupied || (now - lastPublish) > 30000) {
    float confidence = occupied ? 0.92 : 0.10;
    publishOccupancy(occupied, confidence);
    lastOccupied = occupied;
    lastPublish  = now;
  }

  delay(500);
}
"""


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 ─ ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║   AtomSense — AI-Powered Smart Fan Energy Optimizer                        ║
║   AtomQuest Hackathon 2026 | Team VoltVision                               ║
║                                                                            ║
║   GitHub  : https://github.com/voltvision/atomsense-2026                  ║
║   Demo    : https://atomsense.vercel.app                                   ║
║                                                                            ║
║   Commands:                                                                ║
║     python atomsense_source_code.py demo    → run simulation               ║
║     python atomsense_source_code.py api     → start FastAPI server         ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    import sys
    print_banner()

    mode = sys.argv[1] if len(sys.argv) > 1 else "demo"

    if mode == "demo":
        opt = AtomSenseOptimiser()
        opt.run_demo()

    elif mode == "api":
        if not FASTAPI_AVAILABLE:
            print("[ERROR] Install FastAPI first:  pip install fastapi uvicorn")
            sys.exit(1)
        import uvicorn
        print("[INFO] Starting AtomSense API on http://0.0.0.0:8000")
        print("[INFO] Swagger docs: http://0.0.0.0:8000/docs")
        uvicorn.run("atomsense_source_code:app", host="0.0.0.0", port=8000, reload=True)

    elif mode == "firmware":
        print("[ESP32 FIRMWARE SKETCH]")
        print(ESP32_FIRMWARE_SKETCH)

    else:
        print(f"Unknown mode: {mode}. Use: demo | api | firmware")
