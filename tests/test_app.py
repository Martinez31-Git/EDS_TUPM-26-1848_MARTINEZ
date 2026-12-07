import unittest

from app import create_app
from models import User, db


class ResearchAppTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-key",
                "SQLALCHEMY_DATABASE_URI": "sqlite://",
                "WTF_CSRF_ENABLED": False,
            }
        )
        self.client = self.app.test_client()
        with self.app.app_context():
            user = User(email="test@example.com", password="hashed")
            db.session.add(user)
            db.session.commit()
            self.user_id = user.id

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()

    def login_session(self):
        with self.client.session_transaction() as session:
            session["_user_id"] = str(self.user_id)
            session["_fresh"] = True

    def test_research_dashboard_and_output_require_login(self):
        self.assertEqual(self.client.get("/research").status_code, 302)
        self.assertEqual(
            self.client.get("/research/output/calibration_curve.png").status_code,
            302,
        )
        self.login_session()
        self.assertEqual(self.client.get("/research").status_code, 200)
        prediction_download = self.client.get("/research/output/predictions.csv")
        self.assertEqual(prediction_download.status_code, 200)
        self.assertIn(b"p_malignant", prediction_download.data[:300])
        prediction_download.close()
        bin_download = self.client.get("/research/output/calibration_bins.csv")
        self.assertEqual(bin_download.status_code, 200)
        bin_download.close()

    def test_logout_is_post_only(self):
        self.assertEqual(self.client.get("/logout").status_code, 405)
        self.login_session()
        self.assertEqual(self.client.post("/logout").status_code, 302)

    def test_unknown_research_output_is_not_served(self):
        self.login_session()
        self.assertEqual(self.client.get("/research/output/app.db").status_code, 404)


class CsrfTests(unittest.TestCase):
    def test_post_without_csrf_token_is_rejected(self):
        app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-key",
                "SQLALCHEMY_DATABASE_URI": "sqlite://",
                "WTF_CSRF_ENABLED": True,
            }
        )
        response = app.test_client().post("/login", data={})
        self.assertEqual(response.status_code, 400)
        with app.app_context():
            db.session.remove()
            db.drop_all()


if __name__ == "__main__":
    unittest.main()
