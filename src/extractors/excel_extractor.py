"""
Excel Extractor Module
Handles reading and parsing Excel files in various formats
"""
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ExcelExtractor:
	"""Extract data from Excel files with automatic format detection"""

	SUPPORTED_EXTENSIONS = {'.xlsx', '.xls', '.csv'}

	def __init__(self):
		self.detected_sheets = []

	def validate_file(self, file_path: Path) -> bool:
		"""Check if file is a supported Excel format"""
		if not file_path.exists():
			raise FileNotFoundError(f"File not found: {file_path}")

		if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
			raise ValueError(
				f"Unsupported file format: {file_path.suffix}. "
				f"Supported: {', '.join(self.SUPPORTED_EXTENSIONS)}"
			)

		return True

	def read_file(
		self,
		file_path: Path,
		sheet_name: Optional[str] = None,
		header_row: int = 0
	) -> pd.DataFrame:
		"""
		Read Excel/CSV file and return DataFrame

		Args:
			file_path: Path to the file
			sheet_name: Specific sheet name (None for first sheet)
			header_row: Row to use as header (0-indexed)

		Returns:
			DataFrame with the file contents
		"""
		self.validate_file(file_path)

		suffix = file_path.suffix.lower()

		try:
			if suffix == '.csv':
				df = pd.read_csv(file_path, header=header_row)
			elif suffix in {'.xlsx', '.xls'}:
				if sheet_name:
					df = pd.read_excel(file_path, sheet_name=sheet_name, header=header_row)
				else:
					# Read first sheet by default
					xl_file = pd.ExcelFile(file_path)
					self.detected_sheets = xl_file.sheet_names
					sheet_name = self.detected_sheets[0]
					df = pd.read_excel(xl_file, sheet_name=sheet_name, header=header_row)
			else:
				raise ValueError(f"Unsupported format: {suffix}")

			logger.info(f"Successfully read {file_path} (sheet: {sheet_name})")
			logger.info(f"Detected {len(df.columns)} columns, {len(df)} rows")

			return df

		except Exception as e:
			logger.error(f"Error reading file {file_path}: {e}")
			raise

	def get_sheet_names(self, file_path: Path) -> List[str]:
		"""Get list of available sheet names from Excel file"""
		self.validate_file(file_path)

		if file_path.suffix.lower() == '.csv':
			return ['CSV']

		try:
			xl_file = pd.ExcelFile(file_path)
			return xl_file.sheet_names
		except Exception as e:
			logger.error(f"Error getting sheet names: {e}")
			return []

	def extract_headers(self, df: pd.DataFrame) -> List[str]:
		"""Extract column headers from DataFrame"""
		return [str(col).strip() for col in df.columns.tolist()]

	def preview_data(
		self,
		file_path: Path,
		rows: int = 5
	) -> Tuple[List[str], List[Dict[str, Any]]]:
		"""
		Get a preview of the data (headers + first N rows)

		Returns:
			Tuple of (headers, list of row dicts)
		"""
		df = self.read_file(file_path)
		headers = self.extract_headers(df)

		preview_df = df.head(rows).fillna('')
		rows_data = preview_df.to_dict('records')

		return headers, rows_data

	def extract_all_sheets(self, file_path: Path) -> Dict[str, pd.DataFrame]:
		"""Extract all sheets from an Excel file"""
		self.validate_file(file_path)

		if file_path.suffix.lower() == '.csv':
			return {'CSV': self.read_file(file_path)}

		result = {}
		sheet_names = self.get_sheet_names(file_path)

		for sheet_name in sheet_names:
			try:
				df = pd.read_excel(file_path, sheet_name=sheet_name)
				result[sheet_name] = df
				logger.info(f"Extracted sheet '{sheet_name}': {len(df)} rows")
			except Exception as e:
				logger.warning(f"Failed to extract sheet '{sheet_name}': {e}")

		return result
