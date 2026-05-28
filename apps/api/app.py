from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2] / "django_app"


def main():
    print("The standalone frontend has been retired.")
    print("Use the Django project instead:")
    print(f"  cd '{PROJECT_DIR}'")
    print("  .venv/bin/python manage.py runserver")


if __name__ == "__main__":
    main()
