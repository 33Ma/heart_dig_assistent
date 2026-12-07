"""Windows desktop entry point for CardioAccountMgr."""

import sys

from PySide6.QtCore import QEvent, QPointF, QSignalBlocker, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

from CardioAccountMgr.accounts import Account, load_accounts


APP_NAME = "CardioAccountMgr"
STYLE = """
QWidget#window { background: #f4f8fa; color: #132e39; }
QFrame#header { background: #102e3a; }
QLabel#brand { color: #f4fbfd; }
QLabel#subtitle { color: #afc8d2; }
QFrame#accountPane { background: #e7f0f3; border-right: 1px solid #d4e1e6; }
QLabel#caption { color: #425f6b; }
QLabel#detailTitle { color: #132e39; }
QLabel#status { color: #425f6b; }
QLabel#status[warning="true"] { color: #8b3b20; }
QListWidget { background: transparent; border: 0; outline: 0; }
QListWidget::item { color: #132e39; padding: 9px 10px; margin-bottom: 3px; border-radius: 5px; }
QListWidget::item:hover { background: #d9e7eb; }
QListWidget::item:selected { background: #c8e9df; color: #10362d; }
QListWidget::item:focus { border: 1px solid #258474; }
QScrollBar:vertical { width: 7px; background: transparent; }
QScrollBar::handle:vertical { min-height: 24px; background: #a9c1ca; border-radius: 3px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QLineEdit, QLabel#unavailable {
    color: #132e39; background: #ffffff; border: 1px solid #c8d8df;
    border-radius: 5px; padding: 0 11px;
}
QLineEdit:focus { border-color: #258474; selection-background-color: #14675b; }
QLabel#unavailable { color: #425f6b; background: #eef4f6; }
QPushButton { border: 1px solid transparent; border-radius: 5px; padding: 0 12px; }
QPushButton#reveal { background: #086757; color: #ffffff; }
QPushButton#reveal:hover { background: #075447; }
QPushButton#reveal:pressed { background: #064137; }
QPushButton#reveal:focus { border: 2px solid #81dac3; }
QPushButton#refresh { background: #f4f8fa; color: #183c48; border-color: #b9ccd4; }
QPushButton#refresh:hover { background: #dae9ee; }
QPushButton#refresh:pressed { background: #cddfe6; }
QPushButton#refresh:focus { border-color: #258474; }
"""


def pulse_mark(size: int) -> QPixmap:
    mark = QPixmap(size, size)
    mark.fill(Qt.GlobalColor.transparent)
    painter = QPainter(mark)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 44, size / 44)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#a2eed5"))
    painter.drawRoundedRect(0, 0, 44, 44, 10, 10)
    pen = QPen(QColor("#154a43"), 2.5)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in (
        (8, 23), (15, 23), (19, 17), (23, 30), (27, 13), (31, 23), (36, 23),
    )]))
    painter.end()
    return mark


class AccountWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.accounts: list[Account] = []
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(QIcon(pulse_mark(64)))
        self.resize(790, 450)
        self.setMinimumSize(688, 405)

        surface = QWidget()
        surface.setObjectName("window")
        self.setCentralWidget(surface)
        layout = QVBoxLayout(surface)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(0)
        body.addWidget(self._build_account_pane())
        body.addWidget(self._build_details(), 1)
        layout.addLayout(body, 1)
        self.setStyleSheet(STYLE)
        self.reload_accounts()
        self.account_list.setFocus()

    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("header")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(25, 17, 25, 17)
        layout.setSpacing(15)
        mark = QLabel()
        mark.setPixmap(pulse_mark(44))
        layout.addWidget(mark)
        title = QLabel(APP_NAME)
        title.setObjectName("brand")
        title.setFont(QFont("Bahnschrift", 20, QFont.Weight.DemiBold))
        description = QLabel("CardioScope 本机账号")
        description.setObjectName("subtitle")
        text = QVBoxLayout()
        text.setSpacing(1)
        text.addWidget(title)
        text.addWidget(description)
        layout.addLayout(text, 1)
        return header

    def _build_account_pane(self) -> QFrame:
        pane = QFrame()
        pane.setObjectName("accountPane")
        pane.setFixedWidth(244)
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(18, 20, 18, 20)
        layout.setSpacing(12)

        toolbar = QHBoxLayout()
        self.count = QLabel()
        self.count.setObjectName("caption")
        toolbar.addWidget(self.count, 1)
        refresh = QPushButton("刷新")
        refresh.setObjectName("refresh")
        refresh.setFixedHeight(31)
        refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        refresh.setShortcut("F5")
        refresh.setToolTip("刷新账号列表（F5）")
        refresh.clicked.connect(self.reload_accounts)
        toolbar.addWidget(refresh)
        layout.addLayout(toolbar)

        self.account_list = QListWidget()
        self.account_list.setAccessibleName("账号列表")
        self.account_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.account_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.account_list.currentRowChanged.connect(self.show_account)
        layout.addWidget(self.account_list, 1)

        self.load_status = QLabel()
        self.load_status.setObjectName("status")
        self.load_status.setWordWrap(True)
        layout.addWidget(self.load_status)
        return pane

    def _build_details(self) -> QWidget:
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(30, 23, 30, 25)
        layout.setSpacing(8)
        title = QLabel("账号详情")
        title.setObjectName("detailTitle")
        title.setFont(QFont("Microsoft YaHei UI", 16, QFont.Weight.DemiBold))
        layout.addWidget(title)
        self.account_type = QLabel()
        self.account_type.setObjectName("caption")
        layout.addWidget(self.account_type)
        layout.addSpacing(10)

        self.name_value = self._value_field()
        name_label = QLabel("账号名称")
        name_label.setBuddy(self.name_value)
        self.name_value.setAccessibleName(name_label.text())
        layout.addWidget(name_label)
        layout.addWidget(self.name_value)
        layout.addSpacing(8)

        self.password_value = self._value_field()
        self.password_value.setEchoMode(QLineEdit.EchoMode.Password)
        password_label = QLabel("密码")
        password_label.setBuddy(self.password_value)
        self.password_value.setAccessibleName(password_label.text())
        layout.addWidget(password_label)

        demo_row = QWidget()
        password_layout = QHBoxLayout(demo_row)
        password_layout.setContentsMargins(0, 0, 0, 0)
        password_layout.setSpacing(8)
        password_layout.addWidget(self.password_value, 1)
        self.reveal = QPushButton("显示密码")
        self.reveal.setObjectName("reveal")
        self.reveal.setFixedSize(98, 39)
        self.reveal.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reveal.clicked.connect(self.toggle_password)
        password_layout.addWidget(self.reveal)

        unavailable = QLabel("原密码不可查看")
        unavailable.setObjectName("unavailable")
        unavailable.setFixedHeight(39)
        self.password_row = QStackedWidget()
        self.password_row.addWidget(demo_row)
        self.password_row.addWidget(unavailable)
        self.password_row.setFixedHeight(39)
        layout.addWidget(self.password_row)

        self.password_hint = QLabel()
        self.password_hint.setObjectName("status")
        self.password_hint.setWordWrap(True)
        layout.addWidget(self.password_hint)
        layout.addStretch(1)
        return pane

    @staticmethod
    def _value_field() -> QLineEdit:
        field = QLineEdit()
        field.setReadOnly(True)
        field.setFixedHeight(39)
        field.setFont(QFont("Consolas", 12))
        return field

    def reload_accounts(self) -> None:
        current = self.account_list.currentRow()
        previous = self.accounts[current].name.casefold() if current >= 0 else None
        self.hide_password()
        self.accounts, problems = load_accounts()
        selected = 0
        with QSignalBlocker(self.account_list):
            self.account_list.clear()
            for index, account in enumerate(self.accounts):
                item = QListWidgetItem(account.name)
                item.setToolTip(account.name)
                self.account_list.addItem(item)
                if account.name.casefold() == previous:
                    selected = index
            self.account_list.setCurrentRow(selected)
        self.show_account(selected)
        self.count.setText(f"账号（{len(self.accounts)}）")
        status = ""
        if problems:
            status = "账号库读取失败，可刷新重试"
        elif len(self.accounts) == 1:
            status = "尚无本机注册账号"
        self.load_status.setText(status)
        self.load_status.setToolTip("\n\n".join(problems))
        self.load_status.setProperty("warning", bool(problems))
        self.load_status.style().unpolish(self.load_status)
        self.load_status.style().polish(self.load_status)
        self.load_status.setVisible(bool(status))

    def show_account(self, row: int) -> None:
        if row < 0:
            return
        account = self.accounts[row]
        self.hide_password()
        self.name_value.setText(account.name)
        self.name_value.setCursorPosition(0)
        demo = account.demo_password is not None
        self.account_type.setText("内置演示账号" if demo else "本机注册账号")
        self.password_row.setCurrentIndex(0 if demo else 1)
        self.password_hint.setText("离开窗口时会自动隐藏密码。" if demo else "CardioScope 仅保存加盐后的密码哈希。")

    def toggle_password(self) -> None:
        if self.password_value.echoMode() == QLineEdit.EchoMode.Normal:
            self.hide_password()
            return
        password = self.accounts[self.account_list.currentRow()].demo_password
        if password is not None:
            self.password_value.setEchoMode(QLineEdit.EchoMode.Normal)
            self.password_value.setText(password)
            self.password_value.setCursorPosition(0)
            self.reveal.setText("隐藏密码")

    def hide_password(self) -> None:
        self.password_value.setEchoMode(QLineEdit.EchoMode.Password)
        self.password_value.setText("••••••••")
        self.reveal.setText("显示密码")

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.WindowDeactivate:
            self.hide_password()
        return super().event(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setFont(QFont("Microsoft YaHei UI", 10))
    window = AccountWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
