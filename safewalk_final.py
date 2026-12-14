import os
import io
import time
import sqlite3
from datetime import datetime
from pathlib import Path

import streamlit as st
import networkx as nx
import mesa
from mesa import Agent, Model
import qrcode
from PIL import Image

try:
    import cv2
    import numpy as np
    QR_SCAN_AVAILABLE = True
except ImportError:
    QR_SCAN_AVAILABLE = False

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "safewalk_mesa.db"
UPLOAD_DIR = APP_DIR / "safewalk_blueprints"
UPLOAD_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="SafeWalk AI | Mesa ABM",
    page_icon="🛡️",
    layout="wide"
)

# =========================================================
# DATABASE
# =========================================================
def connect_db():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    with connect_db() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS paths(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                start TEXT NOT NULL,
                end TEXT NOT NULL,
                distance REAL NOT NULL,
                lighting TEXT NOT NULL,
                security INTEGER NOT NULL,
                isolated INTEGER NOT NULL,
                accessible INTEGER NOT NULL DEFAULT 1,
                active INTEGER NOT NULL DEFAULT 1
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS sos_requests(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created TEXT,
                name TEXT,
                contact TEXT,
                location TEXT,
                destination TEXT,
                message TEXT,
                status TEXT DEFAULT 'Pending'
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS walks(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started TEXT,
                name TEXT,
                origin TEXT,
                destination TEXT,
                last_location TEXT,
                status TEXT DEFAULT 'Active'
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS safety_updates(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created TEXT,
                location TEXT,
                lighting TEXT,
                security INTEGER,
                note TEXT
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS blueprints(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created TEXT,
                building TEXT,
                floor TEXT,
                filename TEXT
            )
        """)
        count = con.execute("SELECT COUNT(*) FROM paths").fetchone()[0]
        if count == 0:
            demo_paths = [
                ("Main Gate", "Library", 3, "Good", 1, 0, 1),
                ("Main Gate", "CSE Block", 4, "Good", 1, 0, 1),
                ("Library", "CSE Block", 2, "Good", 1, 0, 1),
                ("Library", "Cafeteria", 3, "Poor", 0, 1, 1),
                ("CSE Block", "Cafeteria", 2, "Good", 1, 0, 1),
                ("CSE Block", "Admin Block", 3, "Good", 1, 0, 1),
                ("Cafeteria", "Hostel", 4, "Poor", 0, 1, 1),
                ("Admin Block", "Hostel", 3, "Good", 1, 0, 1),
                ("Admin Block", "Auditorium", 2, "Good", 1, 0, 1),
                ("Auditorium", "Hostel", 3, "Good", 1, 0, 1),
                ("Library", "Admin Block", 5, "Poor", 0, 1, 1),
            ]
            con.executemany("""
                INSERT INTO paths(start,end,distance,lighting,security,isolated,accessible)
                VALUES(?,?,?,?,?,?,?)
            """, demo_paths)

def read_rows(sql, params=()):
    with connect_db() as con:
        return con.execute(sql, params).fetchall()

def write(sql, params=()):
    with connect_db() as con:
        con.execute(sql, params)

def active_paths():
    return read_rows("""
        SELECT id,start,end,distance,lighting,security,isolated,accessible
        FROM paths WHERE active=1 ORDER BY id
    """)

def campus_locations():
    names = set()
    for row in active_paths():
        names.update([row[1], row[2]])
    return sorted(names)

init_db()

# =========================================================
# MESA AGENT-BASED MODEL
# =========================================================
class StudentAgent(Agent):
    """Represents a student who requests a route and moves through campus."""

    def __init__(self, model, name="Student", current_location="Main Gate"):
        super().__init__(model)
        self.name = name
        self.current_location = current_location
        self.destination = None
        self.route = []
        self.route_status = "Waiting for a route"
        self.sos_requested = False

    def request_route(self, destination, accessible_only=False):
        self.destination = destination
        self.model.route_request = {
            "origin": self.current_location,
            "destination": destination,
            "accessible_only": accessible_only
        }
        self.route_status = "Route requested from SafeWalk Agent"

    def step(self):
        # The Student Agent receives the route recommendation from SafeWalk Agent.
        if self.model.last_route:
            self.route = list(self.model.last_route)
            self.route_status = "Route received"
        if self.sos_requested:
            self.route_status = "Emergency assistance requested"


class PathAgent(Agent):
    """Represents one walkable campus connection and its current conditions."""

    def __init__(self, model, start, end, distance, lighting,
                 security_present, isolated, accessible=True):
        super().__init__(model)
        self.start = start
        self.end = end
        self.distance = float(distance)
        self.lighting = lighting
        self.security_present = bool(security_present)
        self.isolated = bool(isolated)
        self.accessible = bool(accessible)

    def safety_weight(self):
        # Illustrative planning weights, not a real-world risk probability.
        weight = self.distance
        if self.lighting != "Good":
            weight += 10
        if not self.security_present:
            weight += 8
        if self.isolated:
            weight += 6
        return weight

    def step(self):
        # Path Agent reports the current edge conditions to the model.
        self.model.path_condition_log[(self.start, self.end)] = {
            "lighting": self.lighting,
            "security": self.security_present,
            "isolated": self.isolated,
            "accessible": self.accessible,
            "distance": self.distance
        }


class SecurityAgent(Agent):
    """Represents a campus security point and reports availability."""

    def __init__(self, model, location, available=True):
        super().__init__(model)
        self.location = location
        self.available = bool(available)

    def step(self):
        self.model.security_status[self.location] = self.available


class SafeWalkAgent(Agent):
    """Coordinates Path, Security and Student agents to recommend a route."""

    def __init__(self, model):
        super().__init__(model)
        self.last_explanation = "Waiting for a student request"
        self.last_score = None

    def step(self):
        request = self.model.route_request
        if not request:
            return

        origin = request["origin"]
        destination = request["destination"]
        accessible_only = request["accessible_only"]

        graph = nx.Graph()
        for path_agent in self.model.path_agents:
            if accessible_only and not path_agent.accessible:
                continue
            graph.add_edge(
                path_agent.start,
                path_agent.end,
                weight=path_agent.safety_weight(),
                distance=path_agent.distance,
                lighting=path_agent.lighting,
                security=path_agent.security_present,
                isolated=path_agent.isolated,
                accessible=path_agent.accessible
            )

        try:
            route = nx.shortest_path(
                graph, origin, destination, weight="weight"
            )
            self.model.last_route = route
            score = 0
            distance = 0
            for a, b in zip(route, route[1:]):
                edge = graph[a][b]
                score += edge["weight"]
                distance += edge["distance"]
            self.last_score = score
            self.last_explanation = (
                f"Evaluated {len(route)-1} path connection(s); "
                f"walking distance {distance:g} units; "
                f"safety-weighted score {score:g}."
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            self.model.last_route = []
            self.last_score = None
            self.last_explanation = "No connected route is available."

        self.model.route_request = None


class SafeWalkModel(Model):
    """Mesa model that coordinates all SafeWalk agents for one campus."""

    def __init__(self, path_rows, student_name="Demo Student",
                 origin="Main Gate"):
        super().__init__()
        self.tick_count = 0
        self.route_request = None
        self.last_route = []
        self.path_condition_log = {}
        self.security_status = {}
        self.path_agents = []
        self.security_agents = []

        for row in path_rows:
            _, start, end, distance, lighting, security, isolated, accessible = row
            agent = PathAgent(
                self, start, end, distance, lighting,
                security, isolated, accessible
            )
            self.path_agents.append(agent)

        locations = set()
        for agent in self.path_agents:
            locations.update([agent.start, agent.end])

        for location in sorted(locations):
            # Demo security points are based on the admin-verified path data.
            nearby = [
                p.security_present for p in self.path_agents
                if location in (p.start, p.end)
            ]
            security_agent = SecurityAgent(
                self, location, available=any(nearby)
            )
            self.security_agents.append(security_agent)

        self.student_agent = StudentAgent(
            self, name=student_name, current_location=origin
        )
        self.safewalk_agent = SafeWalkAgent(self)

    def step(self):
        # Staged activation makes agent communication clear and repeatable:
        # Path -> Security -> SafeWalk -> Student.
        for agent in self.path_agents:
            agent.step()
        for agent in self.security_agents:
            agent.step()
        self.safewalk_agent.step()
        self.student_agent.step()
        self.tick_count += 1


def build_model(origin="Main Gate", student_name="Demo Student"):
    return SafeWalkModel(active_paths(), student_name, origin)

# =========================================================
# QR UTILITIES
# =========================================================
def qr_image(location):
    image = qrcode.make("SAFEWALK_CAMPUS_LOCATION:" + location)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer

def read_qr(uploaded_file):
    if not QR_SCAN_AVAILABLE:
        return None
    try:
        image = Image.open(uploaded_file).convert("RGB")
        array = np.array(image)
        detector = cv2.QRCodeDetector()
        decoded, _, _ = detector.detectAndDecode(array)
        prefix = "SAFEWALK_CAMPUS_LOCATION:"
        if decoded.startswith(prefix):
            return decoded[len(prefix):]
    except Exception:
        return None
    return None

# =========================================================
# SESSION STATE AND STYLE
# =========================================================
if "admin_logged_in" not in st.session_state:
    st.session_state.admin_logged_in = False
if "qr_location" not in st.session_state:
    st.session_state.qr_location = None
if "mesa_model" not in st.session_state:
    st.session_state.mesa_model = None

st.markdown("""
<style>
    .main-title {font-size: 2.25rem; font-weight: 750;}
    div.stButton > button[kind="primary"] {
        background: #8f2438; border-color: #8f2438; color: white;
    }
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.07);
        padding: 12px; border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🛡️ SafeWalk AI</div>', unsafe_allow_html=True)
st.caption("Mesa-based Agent Simulation • Campus Safety Navigation")
st.info(
    "Prototype only: route recommendations depend on administrator-entered campus data. "
    "They do not guarantee safety or replace campus emergency procedures."
)

page = st.radio(
    "Navigation",
    ["Student Home", "Mesa ABM Simulation", "QR Location",
     "Walking Session", "SOS Assistance", "Admin Dashboard"],
    horizontal=True,
    label_visibility="collapsed"
)

# =========================================================
# STUDENT HOME
# =========================================================
if page == "Student Home":
    st.header("Find a safer available route")
    locations = campus_locations()
    if len(locations) < 2:
        st.warning("Add campus paths in Admin Dashboard first.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            origin = st.selectbox("📍 Current location", locations)
        with c2:
            destination = st.selectbox(
                "🎯 Destination", [x for x in locations if x != origin]
            )
        student_name = st.text_input("Student name or alias", value="Student")
        accessible = st.checkbox("Prefer wheelchair-accessible paths only")

        if st.button("Find Safer Route", type="primary"):
            model = build_model(origin, student_name)
            model.student_agent.request_route(destination, accessible)
            model.step()
            st.session_state.mesa_model = model

            if model.last_route:
                st.success("SafeWalk Agent generated a route recommendation.")
                st.subheader("Recommended route")
                st.write(" → ".join(model.last_route))
                total_distance = 0
                for a, b in zip(model.last_route, model.last_route[1:]):
                    edge = next(
                        p for p in model.path_agents
                        if {p.start, p.end} == {a, b}
                    )
                    total_distance += edge.distance
                    with st.container(border=True):
                        st.write(f"**{a} → {b}**")
                        st.write(
                            f"Distance: {edge.distance:g} units · "
                            f"Lighting: {edge.lighting} · "
                            f"Security presence verified: "
                            f"{'Yes' if edge.security_present else 'No'} · "
                            f"Isolated: {'Yes' if edge.isolated else 'No'}"
                        )
                m1, m2 = st.columns(2)
                m1.metric("Walking distance", f"{total_distance:g} units")
                m2.metric("Mesa simulation step", model.tick_count)
                st.info(model.safewalk_agent.last_explanation)
                st.caption(
                    "The weighted score is a prototype planning value, not a measured "
                    "safety or crime-risk probability."
                )
            else:
                st.error(model.safewalk_agent.last_explanation)

    st.divider()
    st.subheader("Latest campus safety updates")
    updates = read_rows("""
        SELECT created,location,lighting,security,note
        FROM safety_updates ORDER BY id DESC LIMIT 5
    """)
    if updates:
        for item in updates:
            st.write(
                f"**{item[1]}** · Lighting: {item[2]} · "
                f"Security verified: {'Yes' if item[3] else 'No'}"
            )
            st.caption(f"{item[0]} — {item[4]}")
    else:
        st.caption("No campus safety updates published.")

# =========================================================
# MESA SIMULATION PAGE
# =========================================================
elif page == "Mesa ABM Simulation":
    st.header("Mesa Agent-Based Modelling")
    st.write(
        "This page runs a Mesa model containing Student, Path, Security and SafeWalk agents. "
        "Each simulation step activates them in stages."
    )

    if st.button("Create / Reset Mesa Simulation"):
        locations = campus_locations()
        start = locations[0] if locations else "Main Gate"
        st.session_state.mesa_model = build_model(start, "Demo Student")

    model = st.session_state.mesa_model
    if model is None:
        st.info("Click 'Create / Reset Mesa Simulation' to create the agents.")
    else:
        st.subheader("Agent overview")
        metrics = st.columns(4)
        metrics[0].metric("Student Agents", 1)
        metrics[1].metric("Path Agents", len(model.path_agents))
        metrics[2].metric("Security Agents", len(model.security_agents))
        metrics[3].metric("SafeWalk Agents", 1)

        st.write(f"**Simulation step:** {model.tick_count}")
        st.write("**Activation order:** Path → Security → SafeWalk → Student")

        st.subheader("Agent states")
        agent_rows = [{
            "Agent Type": "StudentAgent",
            "Agent ID": model.student_agent.unique_id,
            "Current State": model.student_agent.route_status
        }]
        for agent in model.path_agents:
            agent_rows.append({
                "Agent Type": "PathAgent",
                "Agent ID": agent.unique_id,
                "Current State": (
                    f"{agent.start} ↔ {agent.end}; {agent.lighting} lighting; "
                    f"security={'Yes' if agent.security_present else 'No'}"
                )
            })
        for agent in model.security_agents:
            agent_rows.append({
                "Agent Type": "SecurityAgent",
                "Agent ID": agent.unique_id,
                "Current State": (
                    f"{agent.location}; "
                    f"{'Available' if agent.available else 'Not verified'}"
                )
            })
        agent_rows.append({
            "Agent Type": "SafeWalkAgent",
            "Agent ID": model.safewalk_agent.unique_id,
            "Current State": model.safewalk_agent.last_explanation
        })
        st.dataframe(agent_rows, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Run 1 Simulation Step", type="primary"):
                model.step()
                st.rerun()
        with c2:
            if st.button("Run 5 Simulation Steps"):
                for _ in range(5):
                    model.step()
                st.rerun()

        if model.student_agent.route:
            st.success("Student Agent route: " + " → ".join(model.student_agent.route))
        st.caption(
            "Agent states are simulated from the campus data entered in this prototype. "
            "Security availability is not connected to live guard tracking."
        )

# =========================================================
# QR LOCATION
# =========================================================
elif page == "QR Location":
    st.header("QR-based campus location")
    locations = campus_locations()
    if locations:
        selected = st.selectbox("Choose a campus location", locations)
        st.image(qr_image(selected), caption=f"QR marker: {selected}", width=220)
        st.download_button(
            "Download QR marker",
            data=qr_image(selected),
            file_name=f"safewalk_{selected.replace(' ', '_')}.png",
            mime="image/png"
        )
    st.divider()
    uploaded = st.file_uploader(
        "Upload a photo of a SafeWalk QR marker",
        type=["png", "jpg", "jpeg"]
    )
    if uploaded:
        found = read_qr(uploaded)
        if found and found in locations:
            st.session_state.qr_location = found
            st.success(f"Location updated to {found}")
        elif not QR_SCAN_AVAILABLE:
            st.error("QR scanner dependencies are missing. Install opencv-python-headless and numpy.")
        else:
            st.error("QR could not be read. Upload a clear image of a SafeWalk QR marker.")
    if st.session_state.qr_location:
        st.metric("Last QR-confirmed location", st.session_state.qr_location)

# =========================================================
# WALKING SESSION
# =========================================================
elif page == "Walking Session":
    st.header("Walking session")
    locations = campus_locations()
    if len(locations) < 2:
        st.warning("Campus paths are not configured yet.")
    else:
        name = st.text_input("Student name or alias", key="walk_name")
        origin_default = st.session_state.qr_location
        origin_index = locations.index(origin_default) if origin_default in locations else 0
        origin = st.selectbox("Starting location", locations, index=origin_index)
        destination = st.selectbox(
            "Destination", [x for x in locations if x != origin], key="walk_dest"
        )
        if st.button("Start Walking Session"):
            if not name.strip():
                st.error("Enter a name or alias.")
            else:
                write("""
                    INSERT INTO walks(started,name,origin,destination,last_location,status)
                    VALUES(?,?,?,?,?,'Active')
                """, (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    name.strip(), origin, destination,
                    st.session_state.qr_location or origin
                ))
                st.success("Walking session started.")
        active = read_rows("""
            SELECT id,started,name,origin,destination,last_location
            FROM walks WHERE status='Active' ORDER BY id DESC
        """)
        if active:
            st.subheader("Active sessions")
            for row in active:
                with st.container(border=True):
                    st.write(f"**{row[2]}:** {row[3]} → {row[4]}")
                    st.caption(f"Started: {row[1]} · Last location: {row[5]}")
                    update_to = st.selectbox(
                        "Update check-in location", locations,
                        key=f"walkloc_{row[0]}"
                    )
                    a, b = st.columns(2)
                    with a:
                        if st.button("Save check-in", key=f"checkin_{row[0]}"):
                            write(
                                "UPDATE walks SET last_location=? WHERE id=?",
                                (update_to, row[0])
                            )
                            st.success("Check-in saved.")
                            st.rerun()
                    with b:
                        if st.button("Complete session", key=f"complete_{row[0]}"):
                            write(
                                "UPDATE walks SET status='Completed' WHERE id=?",
                                (row[0],)
                            )
                            st.success("Session completed.")
                            st.rerun()
        else:
            st.caption("No active walking sessions.")

# =========================================================
# SOS ASSISTANCE
# =========================================================
elif page == "SOS Assistance":
    st.header("Emergency assistance request")
    st.warning(
        "Prototype notice: this form records the request in the local app database "
        "and shows it to the administrator. It does not contact emergency services."
    )
    name = st.text_input("Name or student alias", key="sos_name")
    contact = st.text_input("Contact number (optional)", key="sos_contact")
    locations = ["Unknown / not selected"] + campus_locations()
    default_location = st.session_state.qr_location
    index = locations.index(default_location) if default_location in locations else 0
    location = st.selectbox("Current campus location", locations, index=index)
    destination = st.text_input("Destination (optional)", key="sos_destination")
    message = st.text_area("Assistance details (optional)", key="sos_message")
    confirm = st.checkbox(
        "I understand this submits a request to the prototype admin dashboard."
    )
    if st.button("SEND SOS REQUEST", type="primary"):
        if not confirm:
            st.error("Please confirm before submitting.")
        else:
            write("""
                INSERT INTO sos_requests(created,name,contact,location,destination,message,status)
                VALUES(?,?,?,?,?,?,'Pending')
            """, (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                name.strip() or "Anonymous", contact.strip(), location,
                destination.strip(), message.strip()
            ))
            st.success("SOS request recorded for the admin dashboard.")

# =========================================================
# ADMIN DASHBOARD
# =========================================================
elif page == "Admin Dashboard":
    st.header("Campus administrator dashboard")
    if not st.session_state.admin_logged_in:
        st.write("Sign in to manage campus safety information.")
        pin = st.text_input("Admin PIN", type="password")
        if st.button("Admin Login"):
            expected_pin = os.getenv("SAFEWALK_ADMIN_PIN", "1234")
            if pin == expected_pin:
                st.session_state.admin_logged_in = True
                st.rerun()
            else:
                st.error("Incorrect PIN.")
        st.caption(
            "Demo PIN: 1234. Change SAFEWALK_ADMIN_PIN before any real deployment."
        )
        st.stop()

    if st.button("Log out"):
        st.session_state.admin_logged_in = False
        st.rerun()

    tabs = st.tabs([
        "SOS Requests", "Walking Sessions", "Campus Paths",
        "Safety Updates", "Blueprint Upload", "QR Markers"
    ])

    with tabs[0]:
        st.subheader("SOS requests")
        requests = read_rows("""
            SELECT id,created,name,contact,location,destination,message,status
            FROM sos_requests ORDER BY id DESC
        """)
        if not requests:
            st.info("No SOS requests recorded.")
        for row in requests:
            with st.container(border=True):
                st.write(f"**SOS #{row[0]} — {row[2]} — {row[7]}**")
                st.write(
                    f"Time: {row[1]} · Location: {row[4]} · "
                    f"Contact: {row[3] or 'Not provided'}"
                )
                st.write(f"Destination: {row[5] or 'Not specified'}")
                st.write(f"Details: {row[6] or 'None'}")
                statuses = [
                    "Pending", "Acknowledged",
                    "Assistance dispatched", "Resolved"
                ]
                new_status = st.selectbox(
                    "Request status", statuses,
                    index=statuses.index(row[7]),
                    key=f"sos_status_{row[0]}"
                )
                if st.button("Save status", key=f"sos_save_{row[0]}"):
                    write(
                        "UPDATE sos_requests SET status=? WHERE id=?",
                        (new_status, row[0])
                    )
                    st.rerun()

    with tabs[1]:
        st.subheader("Walking sessions")
        sessions = read_rows("""
            SELECT id,started,name,origin,destination,last_location,status
            FROM walks ORDER BY id DESC
        """)
        if sessions:
            st.dataframe([
                {
                    "ID": r[0], "Started": r[1], "Student": r[2],
                    "From": r[3], "To": r[4],
                    "Last Check-in": r[5], "Status": r[6]
                } for r in sessions
            ], use_container_width=True, hide_index=True)
        else:
            st.info("No walking sessions yet.")

    with tabs[2]:
        st.subheader("Manage campus connections")
        with st.form("add_campus_path"):
            a = st.text_input("Start location")
            b = st.text_input("End location")
            distance = st.number_input("Distance units", min_value=0.1, value=2.0)
            lighting = st.selectbox("Lighting", ["Good", "Poor", "Under maintenance"])
            security = st.checkbox("Security presence verified")
            isolated = st.checkbox("Path is isolated")
            accessible = st.checkbox("Wheelchair accessible", value=True)
            submit = st.form_submit_button("Add campus path")
            if submit:
                if a.strip() and b.strip() and a.strip() != b.strip():
                    write("""
                        INSERT INTO paths(start,end,distance,lighting,security,isolated,accessible)
                        VALUES(?,?,?,?,?,?,?)
                    """, (
                        a.strip(), b.strip(), distance, lighting,
                        int(security), int(isolated), int(accessible)
                    ))
                    st.success("Campus path added.")
                    st.rerun()
                else:
                    st.error("Enter two different location names.")
        st.divider()
        for row in active_paths():
            with st.expander(f"{row[1]} ↔ {row[2]}"):
                st.write(
                    f"Distance: {row[3]} · Lighting: {row[4]} · "
                    f"Security verified: {bool(row[5])} · "
                    f"Isolated: {bool(row[6])} · Accessible: {bool(row[7])}"
                )
                if st.button("Deactivate path", key=f"path_off_{row[0]}"):
                    write("UPDATE paths SET active=0 WHERE id=?", (row[0],))
                    st.rerun()

    with tabs[3]:
        st.subheader("Publish safety update")
        locations = campus_locations()
        if locations:
            with st.form("publish_safety_update"):
                location = st.selectbox("Campus location", locations)
                lighting = st.selectbox(
                    "Lighting condition", ["Good", "Poor", "Under maintenance"]
                )
                security = st.checkbox("Security presence currently verified")
                note = st.text_area("Update note")
                submit = st.form_submit_button("Publish update")
                if submit:
                    write("""
                        INSERT INTO safety_updates(created,location,lighting,security,note)
                        VALUES(?,?,?,?,?)
                    """, (
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        location, lighting, int(security), note.strip()
                    ))
                    st.success("Safety update published.")
                    st.rerun()
        else:
            st.info("Add campus paths before publishing updates.")

    with tabs[4]:
        st.subheader("Blueprint upload")
        st.write(
            "Upload and store PDF/PNG/JPG floor plans for administrator reference. "
            "Automatic blueprint-to-graph extraction is not included in this version."
        )
        building = st.text_input("Building name")
        floor = st.text_input("Floor label")
        uploaded = st.file_uploader(
            "Select blueprint", type=["pdf", "png", "jpg", "jpeg"]
        )
        if st.button("Save blueprint"):
            if uploaded and building.strip():
                filename = f"{int(time.time())}_{Path(uploaded.name).name}"
                (UPLOAD_DIR / filename).write_bytes(uploaded.getvalue())
                write("""
                    INSERT INTO blueprints(created,building,floor,filename)
                    VALUES(?,?,?,?)
                """, (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    building.strip(), floor.strip(), filename
                ))
                st.success("Blueprint saved.")
            else:
                st.error("Enter building name and select a file.")
        saved = read_rows("""
            SELECT created,building,floor,filename FROM blueprints ORDER BY id DESC
        """)
        for row in saved:
            st.write(f"{row[1]} · {row[2]} · {row[0]} · {row[3]}")

    with tabs[5]:
        st.subheader("Generate campus QR markers")
        locations = campus_locations()
        if locations:
            selected = st.selectbox("Select junction", locations, key="admin_qr_location")
            st.image(qr_image(selected), width=220)
            st.download_button(
                "Download QR marker",
                data=qr_image(selected),
                file_name=f"{selected.replace(' ', '_')}_QR.png",
                mime="image/png"
            )

st.sidebar.divider()
st.sidebar.caption("SafeWalk AI • Mesa 3 Agent-Based Model")
st.sidebar.caption("Local prototype database: safewalk_mesa.db")
