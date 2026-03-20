import csv
from pathlib import Path

import psycopg2


PG_CONFIG = {
	"host": "192.178.51.30",
	"port": 5432,
	"dbname": "hot_comment",
	"user": "hc_user",
	"password": "12345678",
}


def bool_to_label(value):
	if value is True:
		return 1
	if value is False:
		return 0
	return ""


def export_to_csv(output_path: str = "data/data.csv") -> None:
	output_file = Path(output_path)
	output_file.parent.mkdir(parents=True, exist_ok=True)

	sql = """
		SELECT cid, comment_text, is_pass
		FROM topic_library_candidates
	"""

	conn = psycopg2.connect(**PG_CONFIG)
	try:
		with conn.cursor() as cursor:
			cursor.execute(sql)
			rows = cursor.fetchall()

		with output_file.open("w", newline="", encoding="utf-8-sig") as file:
			writer = csv.writer(file)
			writer.writerow(["cid", "comment_text", "label"])
			for cid, comment_text, is_pass in rows:
				writer.writerow([cid, comment_text, bool_to_label(is_pass)])
	finally:
		conn.close()


if __name__ == "__main__":
	export_to_csv()
	print("Export finished: data/data.csv")
