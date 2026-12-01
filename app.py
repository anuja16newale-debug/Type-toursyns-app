import random
import sqlite3
import string
from datetime import datetime
import folium
from geopy.distance import geodesic
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation

st.set_page_config(
    page_title="TourSync AI - Smart Crowd Coordinator",
    page_icon="🧠",
    layout="wide",
)

DB_FILE = "toursync_ai.db"


def init_db():
  conn = sqlite3.connect(DB_FILE)
  c = conn.cursor()
  c.execute("""
        CREATE TABLE IF NOT EXISTS rooms (
            room_code TEXT PRIMARY KEY,
            coordinator_name TEXT,
            geofence_radius INTEGER DEFAULT 200,
            roll_call_active INTEGER DEFAULT 0,
            meeting_note TEXT DEFAULT 'Stay near the group'
        )
    """)
  c.execute("""
        CREATE TABLE IF NOT EXISTS members (
            room_code TEXT,
            member_name TEXT,
            role TEXT,
            lat REAL,
            lon REAL,
            prev_lat REAL,
            prev_lon REAL,
            speed_mps REAL DEFAULT 0.0,
            sos INTEGER DEFAULT 0,
            checked_in INTEGER DEFAULT 0,
            last_updated TEXT,
            PRIMARY KEY (room_code, member_name)
        )
    """)
  conn.commit()
  conn.close()
    
init_db()

@st.cache_resource
def train_stray_risk_model():
  np.random.seed(42)
  X_train = []
  y_train = []
  for _ in range(600):
    dist_coord = np.random.uniform(0, 600)
    dist_cent = dist_coord * np.random.uniform(0.7, 1.2)
    speed = np.random.uniform(0.0, 3.5)
    stationary_far = 1 if (dist_coord > 120 and speed < 0.2) else 0
    risk = (
        1
        if (
            dist_coord > 180
            or (dist_coord > 110 and speed > 1.8)
            or stationary_far == 1
        )
        else 0
    )
    X_train.append([dist_coord, dist_cent, speed, stationary_far])
    y_train.append(risk)
  clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
  clf.fit(X_train, y_train)
  return clf


rf_model = train_stray_risk_model()


def run_dbscan_clustering(people_records):
  valid_records = [
      p for p in people_records if p[2] is not None and p[3] is not None
  ]
  if len(valid_records) < 2:
    return {p[0]: 0 for p in valid_records}
  coords = np.radians([[p[2], p[3]] for p in valid_records])
  kms_per_radian = 6371.0088
  epsilon = 0.08 / kms_per_radian
  db = DBSCAN(
      eps=epsilon, min_samples=2, algorithm="ball_tree", metric="haversine"
  ).fit(coords)
  return {
      valid_records[idx][0]: int(db.labels_[idx])
      for idx in range(len(valid_records))
  }


def generate_room_code():
  return "".join(random.choices(string.ascii_uppercase + string.digits, k=6))


def get_db_connection():
  return sqlite3.connect(DB_FILE)


def upsert_member(room_code, name, role, lat, lon, sos=None, checked_in=None):
  conn = get_db_connection()
  c = conn.cursor()
  now = datetime.now().strftime("%H:%M:%S")
  c.execute(
      "SELECT lat, lon, sos, checked_in FROM members WHERE room_code=? AND"
      " member_name=?",
      (room_code, name),
  )
  existing = c.fetchone()
  if existing and existing[0] is not None and existing[1] is not None:
    prev_lat, prev_lon, old_sos, old_checkin = existing
    dist_moved = geodesic((prev_lat, prev_lon), (lat, lon)).meters
    speed_mps = round(dist_moved / 8.0, 2)
  else:
    prev_lat, prev_lon = lat, lon
    old_sos = existing[2] if existing else 0
    old_checkin = existing[3] if existing else 0
    speed_mps = 0.0
  final_sos = sos if sos is not None else old_sos
  final_checkin = checked_in if checked_in is not None else old_checkin
  c.execute(
      """
        INSERT INTO members (room_code, member_name, role, lat, lon, prev_lat, prev_lon, speed_mps, sos, checked_in, last_updated)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(room_code, member_name) DO UPDATE SET
            prev_lat=members.lat,
            prev_lon=members.lon,
            lat=excluded.lat,
            lon=excluded.lon,
            speed_mps=excluded.speed_mps,
            sos=excluded.sos,
            checked_in=excluded.checked_in,
            last_updated=excluded.last_updated
    """,
      (
          room_code,
          name,
          role,
          lat,
          lon,
          prev_lat,
          prev_lon,
          speed_mps,
          final_sos,
          final_checkin,
          now,
      ),
  )
  conn.commit()
  conn.close()


st.sidebar.title("🧠 TourSync AI")
st.sidebar.caption("ML-Powered Crowd & Tour Safety")

if "logged_in" not in st.session_state:
  st.session_state.logged_in = False

if not st.session_state.logged_in:
  role = st.sidebar.radio(
      "Select Your Role", ["Coordinator (Admin)", "Tour Member"]
  )
  user_name = st.sidebar.text_input("Your Name", placeholder="e.g., Anuja")
  if role == "Coordinator (Admin)":
    action = st.sidebar.radio(
        "Room Action", ["Create New Tour Room", "Rejoin Existing Room"]
    )
    if action == "Create New Tour Room":
      radius = st.sidebar.slider(
          "Geofence Alert Radius (meters)", 50, 1000, 200, step=50
      )
      if st.sidebar.button("Start AI Tour Room", type="primary"):
        if user_name.strip():
          new_code = generate_room_code()
          conn = get_db_connection()
          c = conn.cursor()
          c.execute(
              "INSERT INTO rooms (room_code, coordinator_name,"
              " geofence_radius) VALUES (?, ?, ?)",
              (new_code, user_name.strip(), radius),
          )
          conn.commit()
          conn.close()
          st.session_state.logged_in = True
          st.session_state.role = "coordinator"
          st.session_state.user_name = user_name.strip()
          st.session_state.room_code = new_code
          st.rerun()
        else:
          st.sidebar.error("Please enter your name.")
    else:
      room_input = (
          st.sidebar.text_input("Enter 6-Digit Room Code").upper().strip()
      )
      if st.sidebar.button("Rejoin Room", type="primary"):
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT room_code FROM rooms WHERE room_code=?", (room_input,))
        if c.fetchone() and user_name.strip():
          st.session_state.logged_in = True
          st.session_state.role = "coordinator"
          st.session_state.user_name = user_name.strip()
          st.session_state.room_code = room_input
          st.rerun()
        else:
          st.sidebar.error("Invalid room code or missing name.")
  else:
    room_input = (
        st.sidebar.text_input("Enter 6-Digit Tour Code").upper().strip()
    )
    if st.sidebar.button("Join Tour Group", type="primary"):
      conn = get_db_connection()
      c = conn.cursor()
      c.execute("SELECT room_code FROM rooms WHERE room_code=?", (room_input,))
      if c.fetchone() and user_name.strip():
        st.session_state.logged_in = True
        st.session_state.role = "member"
        st.session_state.user_name = user_name.strip()
        st.session_state.room_code = room_input
        st.rerun()
      else:
        st.sidebar.error("Tour Room not found or missing name.")
  st.info(
      "👈 Use the sidebar to create an AI Tour Room as a *Coordinator* or join"
      " as a *Tour Member*."
  )
  st.stop()

st_autorefresh(interval=8000, key="gps_sync")

st.sidebar.success(f"*Room Code:* {st.session_state.room_code}")
st.sidebar.write(
    f"*User:* {st.session_state.user_name} ({st.session_state.role.title()})"
)

if st.sidebar.button("Leave / Logout"):
  st.session_state.logged_in = False
  st.rerun()

loc = get_geolocation()

default_lat, default_lon = 18.5204, 73.8567
if loc and "coords" in loc:
  current_lat = loc["coords"]["latitude"]
  current_lon = loc["coords"]["longitude"]
  gps_status = "Live Browser GPS Active"
else:
  current_lat = default_lat + random.uniform(-0.0005, 0.0005)
  current_lon = default_lon + random.uniform(-0.0005, 0.0005)
  gps_status = "Simulated GPS (Allow browser location permission for real GPS)"

st.caption(
    f"📡 Status: {gps_status} | Lat: {current_lat:.5f}, Lon: {current_lon:.5f}"
)

if st.session_state.role == "coordinator":
  upsert_member(
      st.session_state.room_code,
      st.session_state.user_name,
      "coordinator",
      current_lat,
      current_lon,
  )
  conn = get_db_connection()
  c = conn.cursor()
  c.execute(
      "SELECT geofence_radius, roll_call_active, meeting_note FROM rooms WHERE"
      " room_code=?",
      (st.session_state.room_code,),
  )
  room_data = c.fetchone()
  if not room_data:
    conn.close()
    st.error("This room has been closed.")
    st.session_state.logged_in = False
    st.stop()
  radius, roll_call_active, meeting_note = room_data
  st.title(f"🧠 AI Coordinator Dashboard — Room {st.session_state.room_code}")
  col1, col2, col3 = st.columns(3)
  with col1:
    new_radius = st.number_input(
        "Virtual Leash Radius (m)",
        min_value=50,
        max_value=2000,
        value=radius,
        step=50,
    )
    if new_radius != radius:
      c.execute(
          "UPDATE rooms SET geofence_radius=? WHERE room_code=?",
          (new_radius, st.session_state.room_code),
      )
      conn.commit()
      radius = new_radius
  with col2:
    new_note = st.text_input("Broadcast Announcement", value=meeting_note)
    if new_note != meeting_note:
      c.execute(
          "UPDATE rooms SET meeting_note=? WHERE room_code=?",
          (new_note, st.session_state.room_code),
      )
      conn.commit()
  with col3:
    st.write("Group Actions")
    if roll_call_active == 0:
      if st.button("📢 Start Roll Call Check-In", use_container_width=True):
        c.execute(
            "UPDATE rooms SET roll_call_active=1 WHERE room_code=?",
            (st.session_state.room_code,),
        )
        c.execute("
        

st.set_page_config(page_title="TourSync AI - Smart Crowd Coordinator", page_icon="🧠", layout="wide")

DB_FILE = "toursync_ai.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS rooms (
            room_code TEXT PRIMARY KEY,
            coordinator_name TEXT,
            geofence_radius INTEGER DEFAULT 200,
            roll_call_active INTEGER DEFAULT 0,
            meeting_note TEXT DEFAULT 'Stay near the group'
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS members (
            room_code TEXT,
            member_name TEXT,
            role TEXT,
            lat REAL,
            lon REAL,
            prev_lat REAL,
            prev_lon REAL,
            speed_mps REAL DEFAULT 0.0,
            sos INTEGER DEFAULT 0,
            checked_in INTEGER DEFAULT 0,
            last_updated TEXT,
            PRIMARY KEY (room_code, member_name)
        )
    """)
    conn.commit()
    conn.close()

init_db()

@st.cache_resource
def train_stray_risk_model():
    np.random.seed(42)
    X_train = []
    y_train = []
    for _ in range(600):
        dist_coord = np.random.uniform(0, 600)
        dist_cent = dist_coord * np.random.uniform(0.7, 1.2)
        speed = np.random.uniform(0.0, 3.5)
        stationary_far = 1 if (dist_coord > 120 and speed < 0.2) else 0
        risk = 1 if (dist_coord > 180 or (dist_coord > 110 and speed > 1.8) or stationary_far == 1) else 0
        X_train.append([dist_coord, dist_cent, speed, stationary_far])
        y_train.append(risk)
    clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    clf.fit(X_train, y_train)
    return clf

rf_model = train_stray_risk_model()

def run_dbscan_clustering(people_records):
    if len(people_records) < 2:
        return {p[0]: 0 for p in people_records}
    coords = np.radians([[p[2], p[3]] for p in people_records])
    kms_per_radian = 6371.0088
    epsilon = 0.08 / kms_per_radian
    db = DBSCAN(eps=epsilon, min_samples=2, algorithm="ball_tree", metric="haversine").fit(coords)
    return {people_records[idx][0]: int(db.labels_[idx]) for idx in range(len(people_records))}

def generate_room_code():
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=6))

def get_db_connection():
    return sqlite3.connect(DB_FILE)

def upsert_member(room_code, name, role, lat, lon, sos=None, checked_in=None):
    conn = get_db_connection()
    c = conn.cursor()
    now = datetime.now().strftime("%H:%M:%S")
    c.execute("SELECT lat, lon, sos, checked_in FROM members WHERE room_code=? AND member_name=?", (room_code, name))
    existing = c.fetchone()
    if existing:
        prev_lat, prev_lon, old_sos, old_checkin = existing
        dist_moved = geodesic((prev_lat, prev_lon), (lat, lon)).meters
        speed_mps = round(dist_moved / 8.0, 2)
    else:
        prev_lat, prev_lon = lat, lon
        old_sos, old_checkin = 0, 0
        speed_mps = 0.0
    final_sos = sos if sos is not None else old_sos
    final_checkin = checked_in if checked_in is not None else old_checkin
    c.execute("""
        INSERT INTO members (room_code, member_name, role, lat, lon, prev_lat, prev_lon, speed_mps, sos, checked_in, last_updated)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(room_code, member_name) DO UPDATE SET
            prev_lat=members.lat,
            prev_lon=members.lon,
            lat=excluded.lat,
            lon=excluded.lon,
            speed_mps=excluded.speed_mps,
            sos=excluded.sos,
            checked_in=excluded.checked_in,
            last_updated=excluded.last_updated
    """, (room_code, name, role, lat, lon, prev_lat, prev_lon, speed_mps, final_sos, final_checkin, now))
    conn.commit()
    conn.close()

st.sidebar.title("🧠 TourSync AI")
st.sidebar.caption("ML-Powered Crowd & Tour Safety")

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    role = st.sidebar.radio("Select Your Role", ["Coordinator (Admin)", "Tour Member"])
    user_name = st.sidebar.text_input("Your Name", placeholder="e.g., Anuja")
    if role == "Coordinator (Admin)":
        action = st.sidebar.radio("Room Action", ["Create New Tour Room", "Rejoin Existing Room"])
        if action == "Create New Tour Room":
            radius = st.sidebar.slider("Geofence Alert Radius (meters)", 50, 1000, 200, step=50)
            if st.sidebar.button("Start AI Tour Room", type="primary"):
                if user_name.strip():
                    new_code = generate_room_code()
                    conn = get_db_connection()
                    c = conn.cursor()
                    c.execute("INSERT INTO rooms (room_code, coordinator_name, geofence_radius) VALUES (?, ?, ?)",
                              (new_code, user_name.strip(), radius))
                    conn.commit()
                    conn.close()
                    st.session_state.logged_in = True
                    st.session_state.role = "coordinator"
                    st.session_state.user_name = user_name.strip()
                    st.session_state.room_code = new_code
                    st.rerun()
                else:
                    st.sidebar.error("Please enter your name.")
        else:
            room_input = st.sidebar.text_input("Enter 6-Digit Room Code").upper().strip()
            if st.sidebar.button("Rejoin Room", type="primary"):
                conn = get_db_connection()
                c = conn.cursor()
                c.execute("SELECT room_code FROM rooms WHERE room_code=?", (room_input,))
                if c.fetchone() and user_name.strip():
                    st.session_state.logged_in = True
                    st.session_state.role = "coordinator"
                    st.session_state.user_name = user_name.strip()
                    st.session_state.room_code = room_input
                    st.rerun()
                else:
                    st.sidebar.error("Invalid room code or missing name.")
    else:
        room_input = st.sidebar.text_input("Enter 6-Digit Tour Code").upper().strip()
        if st.sidebar.button("Join Tour Group", type="primary"):
            conn = get_db_connection()
            c = conn.cursor()
            c.execute("SELECT room_code FROM rooms WHERE room_code=?", (room_input,))
            if c.fetchone() and user_name.strip():
                st.session_state.logged_in = True
                st.session_state.role = "member"
                st.session_state.user_name = user_name.strip()
                st.session_state.room_code = room_input
                st.rerun()
            else:
                st.sidebar.error("Tour Room not found or missing name.")
    st.info("👈 Use the sidebar to create an AI Tour Room as a *Coordinator* or join as a *Tour Member*.")
    st.stop()

st_autorefresh(interval=8000, key="gps_sync")

st.sidebar.success(f"*Room Code:* {st.session_state.room_code}")
st.sidebar.write(f"*User:* {st.session_state.user_name} ({st.session_state.role.title()})")

if st.sidebar.button("Leave / Logout"):
    st.session_state.logged_in = False
    st.rerun()

loc = get_geolocation()

default_lat, default_lon = 18.5204, 73.8567
if loc and "coords" in loc:
    current_lat = loc["coords"]["latitude"]
    current_lon = loc["coords"]["longitude"]
    gps_status = "Live Browser GPS Active"
else:
    current_lat = default_lat + random.uniform(-0.0005, 0.0005)
    current_lon = default_lon + random.uniform(-0.0005, 0.0005)
    gps_status = "Simulated GPS (Allow browser location permission for real GPS)"

st.caption(f"📡 Status: {gps_status} | Lat: {current_lat:.5f}, Lon: {current_lon:.5f}")

if st.session_state.role == "coordinator":
    upsert_member(st.session_state.room_code, st.session_state.user_name, "coordinator", current_lat, current_lon)
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT geofence_radius, roll_call_active, meeting_note FROM rooms WHERE room_code=?", (st.session_state.room_code,))
    room_data = c.fetchone()
    if not room_data:
        st.error("This room has been closed.")
        st.session_state.logged_in = False
        st.stop()
    radius, roll_call_active, meeting_note = room_data
    st.title(f"🧠 AI Coordinator Dashboard — Room {st.session_state.room_code}")
    col1, col2, col3 = st.columns(3)
    with col1:
        new_radius = st.number_input("Virtual Leash Radius (m)", min_value=50, max_value=2000, value=radius, step=50)
        if new_radius != radius:
            c.execute("UPDATE rooms SET geofence_radius=? WHERE room_code=?", (new_radius, st.session_state.room_code))
            conn.commit()
            radius = new_radius
    with col2:
        new_note = st.text_input("Broadcast Announcement", value=meeting_note)
        if new_note != meeting_note:
            c.execute("UPDATE rooms SET meeting_note=? WHERE room_code=?", (new_note, st.session_state.room_code))
            conn.commit()
    with col3:
        st.write("Group Actions")
        if roll_call_active == 0:
            if st.button("📢 Start Roll Call Check-In", use_container_width=True):
                c.execute("UPDATE rooms SET roll_call_active=1 WHERE room_code=?", (st.session_state.room_code,))
                c.execute("UPDATE members SET checked_in=0 WHERE room_code=?", (st.session_state.room_code,))
                conn.commit()
                st.rerun()
        else:
            if st.button("✅ End Roll Call", use_container_width=True):
                c.execute("UPDATE rooms SET roll_call_active=0 WHERE room_code=?", (st.session_state.room_code,))
                conn.commit()
                st.rerun()
                c.execute("SELECT member_name, role, lat, lon, prev_lat, prev_lon, speed_mps, sos, checked_in, last_updated FROM members WHERE room_code=?", (st.session_state.room_code,))
all_people = c.fetchall()
conn.close()
centroid_lat = float(np.mean([p[2] for p in all_people]))
centroid_lon = float(np.mean([p[3] for p in all_people]))
        valid_coords = [
            (p[2], p[3])
            for p in all_people
            if p[2] is not None and p[3] is not None
        ]
        if valid_coords:
          centroid_lat = float(np.mean([c[0] for c in valid_coords]))
          centroid_lon = float(np.mean([c[1] for c in valid_coords]))
        else:
          centroid_lat = float(current_lat)
          centroid_lon = float(current_lon)
        clusters = run_dbscan_clustering(all_people)
        out_of_bounds = []
        sos_alerts = []
        high_ai_risk = []
        missing_checkin = []
        m = folium.Map(location=[current_lat, current_lon], zoom_start=17)
        folium.Circle(
            location=[current_lat, current_lon],
            radius=radius,
            color="#2563eb",
            fill=True,
            fill_opacity=0.12,
            popup=f"Safe Zone ({radius}m)",
        ).add_to(m)
        if not np.isnan(centroid_lat) and not np.isnan(centroid_lon):
          folium.CircleMarker(
              location=[centroid_lat, centroid_lon],
              radius=8,
              color="#7c3aed",
              fill=True,
              popup="🧠 ML Group Centroid (Center of Crowd)",
          ).add_to(m)
            
member_rows = []
for name, m_role, m_lat, m_lon, p_lat, p_lon, speed, sos, checked_in, last_seen in all_people:
  if m_role == "coordinator":folium.Marker([m_lat, m_lon],
popup=f"👑 {name} (Coordinator)",
icon=folium.Icon(color="blue", icon="star")
).add_to(m)
else:
     dist_coord = int(geodesic((current_lat, current_lon), (m_lat, m_lon)).meters)
     dist_cent = int(geodesic((centroid_lat, centroid_lon), (m_lat, m_lon)).meters)
     stationary_far = 1 if (dist_coord > 120 and speed < 0.2) else 0
     features = np.array([[dist_coord, dist_cent, speed, stationary_far]])
     risk_prob = int(rf_model.predict_proba(features)[0][1] * 100)
     cluster_id = clusters.get(name, 0)
     is_outlier = (cluster_id == -1)
     is_far = dist_coord > radius
if is_far:
 out_of_bounds.append(f"{name} ({dist_coord}m)")
if sos == 1:
 sos_alerts.append(name)
if risk_prob >= 65 or is_outlier:
 high_ai_risk.append(f"{name} (Risk: {risk_prob}%)")
if roll_call_active == 1 and checked_in == 0:
 missing_checkin.append(name)
pred_lat = m_lat + (m_lat - p_lat)
pred_lon = m_lon + (m_lon - p_lon)
if (pred_lat != m_lat) or (pred_lon != m_lon):
 folium.PolyLine([[m_lat, m_lon], [pred_lat, pred_lon]],
color="orange",
weight=3,
dash_array="5, 5",
popup=f"{name} Predicted Path"
).add_to(m)
pin_color = "red" if (is_far or sos == 1 or risk_prob >= 70) else ("orange" if is_outlier else "green")
folium.Marker(
[m_lat, m_lon],
popup=f"{name} | Dist: {dist_coord}m | AI Stray Risk: {risk_prob}% | Cluster: {'Outlier' if is_outlier else f'Group {cluster_id}'}",
icon=folium.Icon(color=pin_color, icon="user")
).add_to(m)
member_rows.append({
"Member": name,
"Dist (m)": dist_coord,
"Speed (m/s)": speed,
"AI Stray Risk": f"{risk_prob}%",
"ML Cluster": "⚠️ Outlier" if is_outlier else f"Cluster {cluster_id}",
"Status": "🚨 SOS!" if sos == 1 else ("⚠️ Far" if is_far else "✅ Safe"),
"Roll Call": "✅ In" if checked_in == 1 else ("⏳ Wait" if roll_call_active == 1 else "—")
})
if sos_alerts:
 st.error(f"🆘 EMERGENCY SOS ALERT FROM: {', '.join(sos_alerts)}")
if high_ai_risk:
 st.warning(f"🧠 AI PREDICTIVE STRAY WARNING: {', '.join(high_ai_risk)} showing separation behavior!")
if out_of_bounds:
 st.warning(f"⚠️ OUTSIDE SAFE RADIUS ({radius}m): {', '.join(out_of_bounds)}")
if roll_call_active == 1:
 if missing_checkin:
  st.info(f"📢 Roll Call Active — Waiting on: {', '.join(missing_checkin)}")
 else:
    st.success("🎉 Roll Call Complete! All members checked in.")
map_col, list_col = st.columns([3, 2])
with map_col:
 st.subheader("Live AI Crowd Map & Trajectory Vectors")
 st_folium(m, width=700, height=400)
 with list_col:
     st.subheader(f"AI Telemetry ({len(member_rows)})")
if member_rows:
 st.dataframe(member_rows, use_container_width=True, hide_index=True)
else:
 st.info("Share the room code with your group so AI analysis begins.")
 st.divider()
if st.button("🗑️ End Tour & Delete All Location Data", type="secondary"):
 conn = get_db_connection()
 c = conn.cursor()
 c.execute("DELETE FROM members WHERE room_code=?", (st.session_state.room_code,))
 c.execute("DELETE FROM rooms WHERE room_code=?", (st.session_state.room_code,))
 conn.commit()
 conn.close()
 st.session_state.logged_in = False
 st.success("Tour ended and all GPS records deleted.")
 st.rerun()
else:
 upsert_member(st.session_state.room_code, st.session_state.user_name, "member", current_lat, current_lon)
 conn = get_db_connection()
 c = conn.cursor()
 c.execute("SELECT coordinator_name, geofence_radius, roll_call_active, meeting_note FROM rooms WHERE room_code=?", (st.session_state.room_code,))
 room_info = c.fetchone()
if not room_info:
    conn.close()
    st.warning("The coordinator has ended this tour.")
    st.session_state.logged_in = False
    st.stop()
coord_name, radius, roll_call_active, meeting_note = room_info
c.execute("SELECT lat, lon FROM members WHERE room_code=? AND role='coordinator'", (st.session_state.room_code,))
coord_loc = c.fetchone()
c.execute("SELECT sos, checked_in, speed_mps FROM members WHERE room_code=? AND member_name=?", (st.session_state.room_code, st.session_state.user_name))
my_status = c.fetchone()
conn.close()
my_sos, my_checkin, my_speed = my_status if my_status else (0, 0, 0.0)
st.title(f"🎒 Tour Member — {st.session_state.user_name}")
st.info(f"📢 Coordinator ({coord_name}) Message: {meeting_note}")
if coord_loc:
 dist = int(geodesic((current_lat, current_lon), coord_loc).meters)
 stationary_far = 1 if (dist > 120 and my_speed < 0.2) else 0
 risk_prob = int(rf_model.predict_proba(np.array([[dist, dist, my_speed, stationary_far]]))[0][1] * 100)
 st.metric("AI Stray Risk Score", f"{risk_prob}%", delta="High Risk" if risk_prob >= 65 else "Safe Zone", delta_color="inverse")
if dist > radius:
 st.error(f"⚠️ You are {dist} meters away from {coord_name}! Please move closer (Limit: {radius}m).")
else:
 st.success(f"✅ You are within the safe zone ({dist} meters from {coord_name}).")
if roll_call_active == 1:
    st.subheader("📋 Roll Call Check-In Requested!")
if my_checkin == 0:
    if st.button("🙋 I Am Here (Confirm Check-In)", type="primary", use_container_width=True):
        upsert_member(st.session_state.room_code, st.session_state.user_name, "member", current_lat, current_lon, checked_in=1)
        st.rerun()
    else:
        st.success("✅ You are checked in!")
        st.divider()
        st.subheader("Emergency Assistance")
if my_sos == 0:
    if st.button("🆘 SEND SOS DISTRESS ALERT", type="primary", use_container_width=True):
        upsert_member(st.session_state.room_code, st.session_state.user_name, "member", current_lat, current_lon, sos=1)
        st.rerun()
else:
    st.error("🚨 SOS Alert is currently active! Your coordinator has been notified.")
    if st.button("Cancel SOS Alert"):
        upsert_member(st.session_state.room_code, st.session_state.user_name, "member", current_lat, current_lon, sos=0)
        st.rerun()          
