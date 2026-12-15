"""Повторить анализ сохранённой выгрузки без сетевых обращений."""
from src import build_db, eda, regression, visualize

if __name__ == "__main__":
    build_db.populate_db()
    eda.main()
    visualize.main()
    regression.main()
