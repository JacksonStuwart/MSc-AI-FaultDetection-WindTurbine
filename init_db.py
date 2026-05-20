#!/usr/bin/env python3
import os
import sys
import json
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import create_app, db
from app.models import Turbine, Sensor, Worker, Analysis, Task, Notification


def seed():
    app = create_app()
    with app.app_context():
        db.drop_all()
        db.create_all()

        print("Seeding database...")

        # --- Turbines ---
        turbines_data = [
            ("WT-001", "North Sea Platform Alpha", 57.48, -1.75, "Normal"),
            ("WT-002", "North Sea Platform Alpha", 57.49, -1.74, "Normal"),
            ("WT-003", "North Sea Platform Beta", 56.50, -2.10, "Watch"),
            ("WT-004", "North Sea Platform Beta", 56.51, -2.09, "Normal"),
            ("WT-005", "Moray Firth East", 57.70, -3.30, "Alert"),
            ("WT-006", "Moray Firth East", 57.71, -3.29, "Normal"),
        ]
        turbines = []
        for name, loc, lat, lon, status in turbines_data:
            t = Turbine(
                name=name, location=loc, latitude=lat, longitude=lon,
                status=status, installed_date=datetime(2021, 6, 15),
                last_maintenance=datetime.utcnow() - timedelta(days=np.random.randint(30, 180)),
            )
            db.session.add(t)
            turbines.append(t)
        db.session.flush()
        print(f"  Created {len(turbines)} turbines")

        # --- Sensors ---
        sensor_configs = [
            ("Main Bearing Accelerometer", "accelerometer", "Main Bearing Drive End", 20000),
            ("Gearbox Accelerometer", "accelerometer", "Gearbox Input Shaft", 20000),
            ("Generator Bearing Sensor", "accelerometer", "Generator Drive End", 25600),
            ("Tower Vibration Sensor", "accelerometer", "Tower Base", 10000),
        ]
        sensors = []
        for t in turbines:
            for sname, stype, sloc, sfreq in sensor_configs:
                s = Sensor(
                    turbine_id=t.id, name=sname, sensor_type=stype,
                    location_on_turbine=sloc, sampling_frequency=sfreq,
                )
                db.session.add(s)
                sensors.append(s)
        db.session.flush()
        print(f"  Created {len(sensors)} sensors")

        # --- Workers ---
        admin1 = Worker(name="Sarah Mitchell", email="admin@windguard.com", phone="+44 7700 100001",
                        role="office_admin", specialization="Operations Manager")
        admin1.set_password("admin123")

        admin2 = Worker(name="David Chen", email="david@windguard.com", phone="+44 7700 100002",
                        role="office_admin", specialization="Chief Engineer")
        admin2.set_password("admin123")

        workers_data = [
            ("John McAlister", "john@windguard.com", "+44 7700 200001", "Bearing Specialist", True),
            ("Emma Wilson", "emma@windguard.com", "+44 7700 200002", "Gearbox Technician", True),
            ("James Fraser", "james@windguard.com", "+44 7700 200003", "Electrical Systems", True),
            ("Sophie Brown", "sophie@windguard.com", "+44 7700 200004", "General Maintenance", False),
            ("Liam Stewart", "liam@windguard.com", "+44 7700 200005", "Blade Specialist", True),
        ]
        field_workers = []
        for wname, wemail, wphone, wspec, wavail in workers_data:
            w = Worker(name=wname, email=wemail, phone=wphone, role="field_worker",
                       specialization=wspec, is_available=wavail)
            w.set_password("worker123")
            db.session.add(w)
            field_workers.append(w)

        db.session.add(admin1)
        db.session.add(admin2)
        db.session.flush()
        print(f"  Created {2 + len(field_workers)} workers (2 admin + {len(field_workers)} field)")

        # --- Sample Analyses ---
        from ml.supermodel import SuperModel
        import pandas as pd

        model = SuperModel(models_dir=os.path.join(os.path.dirname(__file__), "models"))
        loaded = model.load()

        if loaded:
            csv_path = os.path.join(os.path.dirname(__file__), "extracted_features.csv")
            df = pd.read_csv(csv_path)

            sample_indices = list(range(0, len(df), max(1, len(df) // 30)))[:30]
            for i, idx in enumerate(sample_indices):
                row = df.iloc[idx]
                result = model.analyze_csv_features(row.to_dict())

                turbine = turbines[i % len(turbines)]
                analysis = Analysis(
                    turbine_id=turbine.id,
                    sensor_id=sensors[turbine.id * 4 - 4].id if turbine.id * 4 - 4 < len(sensors) else sensors[0].id,
                    timestamp=datetime.utcnow() - timedelta(hours=len(sample_indices) - i),
                    features_json=json.dumps(result["features"]),
                    is_anomaly=result["anomaly"]["is_anomalous"],
                    anomaly_score=result["anomaly"]["score"],
                    fault_type=result["fault"]["type"],
                    fault_confidence=result["fault"]["confidence"],
                    severity_level=result["severity"]["label"],
                    severity_score=result["severity"]["score"],
                    diagnosis_summary=result["diagnosis"]["summary"],
                    likely_causes=json.dumps(result["diagnosis"]["likely_causes"]),
                    recommended_actions=json.dumps(result["diagnosis"]["recommended_actions"]),
                    urgency=result["diagnosis"]["urgency"],
                )
                db.session.add(analysis)

            db.session.flush()
            print(f"  Created {len(sample_indices)} sample analyses")

            # Create tasks for fault analyses
            fault_analyses = Analysis.query.filter_by(is_anomaly=True).limit(3).all()
            for i, fa in enumerate(fault_analyses):
                task = Task(
                    analysis_id=fa.id,
                    turbine_id=fa.turbine_id,
                    assigned_worker_id=field_workers[i].id if i < len(field_workers) else None,
                    title=f"Investigate {fa.fault_type} on {fa.turbine.name}",
                    description=fa.diagnosis_summary,
                    fault_type=fa.fault_type,
                    severity=fa.severity_level,
                    status="Assigned" if i < len(field_workers) else "Open",
                    priority=fa.urgency,
                    assigned_at=datetime.utcnow() if i < len(field_workers) else None,
                )
                db.session.add(task)
                db.session.flush()

                if task.assigned_worker_id:
                    notif = Notification(
                        worker_id=task.assigned_worker_id,
                        task_id=task.id,
                        analysis_id=fa.id,
                        message=f"New task: {task.title} — {task.severity} severity",
                        notification_type="task_assigned",
                    )
                    db.session.add(notif)
                    field_workers[i].is_available = False

            print(f"  Created {len(fault_analyses)} tasks with notifications")
        else:
            print("  [WARN] Models not trained yet. Run train_models.py first for sample analyses.")

        db.session.commit()
        print("\nDatabase seeded successfully!")
        print(f"  Location: {app.config['SQLALCHEMY_DATABASE_URI']}")


if __name__ == "__main__":
    seed()
