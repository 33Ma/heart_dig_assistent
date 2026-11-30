"""Registration and login flows with isolated local account storage."""

import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from core.auth import authenticate, register_account
from ui.login_window import LoginPage, Widget


class RegistrationFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.environment = patch.dict(os.environ, {
            "CARDIO_AUTH_DB": str(self.directory / "accounts.sqlite3"),
            "LOCALAPPDATA": str(self.directory),
        })
        self.environment.start()
        self.settings = QSettings(str(self.directory / "settings.ini"), QSettings.Format.IniFormat)
        self.settings_patch = patch("ui.login_window.QSettings", return_value=self.settings)
        self.settings_patch.start()
        self.page = LoginPage()
        self.page.setStyleSheet(Widget._stylesheet())
        self.page.resize(1000, 820)
        self.page.show()
        self.app.processEvents()

    def tearDown(self):
        self.page.close()
        self.page.deleteLater()
        self.app.processEvents()
        self.settings.sync()
        self.settings_patch.stop()
        self.environment.stop()
        self.temp.cleanup()

    def fill_registration(self, account="doctor01", password="Cardio2026!", confirmation=None):
        self.page.register_tab.click()
        self.page.account_field.set_text(account)
        self.page.password_field.set_text(password)
        self.page.confirm_field.set_text(password if confirmation is None else confirmation)

    def test_register_then_login_using_keyboard(self):
        authenticated = []
        self.page.authenticated.connect(authenticated.append)
        self.fill_registration()
        QTest.keyClick(self.page.password_field.line_edit, Qt.Key.Key_Return)
        self.assertTrue(self.page.confirm_field.line_edit.hasFocus())
        QTest.keyClick(self.page.confirm_field.line_edit, Qt.Key.Key_Return)
        self.assertEqual(authenticated, [])
        self.assertTrue(self.page.password_tab.isChecked())
        self.assertTrue(self.page.confirm_section.isHidden())
        self.assertEqual(self.page.account_field.text(), "doctor01")
        self.assertEqual(self.page.password_field.line_edit.text(), "")
        self.assertEqual(self.page.confirm_field.line_edit.text(), "")
        self.assertIn("注册成功", self.page.message.text())
        self.page.password_field.set_text("Cardio2026!")
        self.page.login_button.click()
        self.assertEqual(authenticated, ["doctor01"])

    def test_mismatched_confirmation_does_not_save_account(self):
        self.fill_registration(confirmation="Different123")
        self.page.login_button.click()
        self.assertIn("不一致", self.page.message.text())
        self.assertTrue(self.page.confirm_field.property("invalid"))
        self.assertFalse((self.directory / "accounts.sqlite3").exists())

    def test_password_rule_and_duplicate_account_are_explained(self):
        self.fill_registration(password="lettersOnly")
        self.page.login_button.click()
        self.assertIn("字母和数字", self.page.message.text())
        self.assertTrue(self.page.login_button.isEnabled())
        register_account("doctor01", "Original123")
        self.page.password_field.set_text("Replacement123")
        self.page.confirm_field.set_text("Replacement123")
        self.page.login_button.click()
        self.assertIn("已存在", self.page.message.text())
        self.assertTrue(self.page.register_tab.isChecked())
        self.assertTrue(authenticate("doctor01", "Original123"))

    def test_mode_switch_clears_passwords_and_restores_login_controls(self):
        self.fill_registration()
        self.assertTrue(self.page.options.isHidden())
        self.assertTrue(self.page.forgot_button.isHidden())
        self.page.password_field.toggle_password_visibility()
        self.page.password_tab.click()
        self.assertFalse(self.page.options.isHidden())
        self.assertFalse(self.page.forgot_button.isHidden())
        self.assertEqual(self.page.password_field.line_edit.text(), "")
        self.assertEqual(self.page.confirm_field.line_edit.text(), "")
        self.assertEqual(self.page.password_field.line_edit.echoMode(), QLineEdit.EchoMode.Password)

    def test_registration_storage_failure_keeps_form_and_allows_retry(self):
        self.fill_registration()
        with patch("ui.login_window.register_account", side_effect=sqlite3.OperationalError("locked")):
            self.page.login_button.click()
        self.assertIn("保存失败", self.page.message.text())
        self.assertTrue(self.page.register_tab.isChecked())
        self.assertTrue(self.page.login_button.isEnabled())
        self.page.login_button.click()
        self.assertIn("注册成功", self.page.message.text())

    def test_login_storage_failure_does_not_emit_authenticated(self):
        authenticated = []
        self.page.authenticated.connect(authenticated.append)
        self.page.account_field.set_text("doctor01")
        self.page.password_field.set_text("Cardio2026!")
        with patch("ui.login_window.authenticate", side_effect=sqlite3.DatabaseError("corrupt")):
            self.page.login_button.click()
        self.assertIn("读取失败", self.page.message.text())
        self.assertEqual(authenticated, [])
        self.assertTrue(self.page.login_button.isEnabled())

    def test_empty_form_explains_required_field_without_saving(self):
        self.page.register_tab.click()
        self.page.login_button.click()
        self.assertIn("注册账号", self.page.message.text())
        self.assertTrue(self.page.account_field.property("invalid"))
        self.assertFalse((self.directory / "accounts.sqlite3").exists())

    def test_theme_rebuild_preserves_registration_draft_and_error(self):
        window = Widget()
        try:
            window.login_page.register_tab.click()
            window.login_page.account_field.set_text("doctor01")
            window.login_page.password_field.set_text("Cardio2026!")
            window.login_page.confirm_field.set_text("Different123")
            window.login_page.login_button.click()
            window._on_theme_changed("dark")
            self.assertTrue(window.login_page.register_tab.isChecked())
            self.assertEqual(window.login_page.account_field.text(), "doctor01")
            self.assertEqual(window.login_page.password_field.line_edit.text(), "Cardio2026!")
            self.assertEqual(window.login_page.confirm_field.line_edit.text(), "Different123")
            self.assertIn("不一致", window.login_page.message.text())
        finally:
            window.close()
            window.deleteLater()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
