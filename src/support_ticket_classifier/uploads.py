"""Read bounded CSV or XLSX uploads without executing formulas."""

import csv
import io
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

from defusedxml.common import DefusedXmlException
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_BATCH_ROWS = 500
_MAX_COLUMNS = 64
_MAX_XLSX_EXPANDED = 20 * 1024 * 1024
_MAX_TICKET_ID = 128


class UploadError(ValueError):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class UploadedTicket:
    row_number: int
    text: object
    ticket_id: str | None = None
    error: str | None = None


def _headers(row):
    if row is None or len(row) > _MAX_COLUMNS:
        raise UploadError("Provide a header row with at most 64 columns.")
    return [str(value or "").strip().casefold() for value in row]


def _tickets(rows) -> list[UploadedTicket]:
    header = _headers(next(rows, None))
    text_columns = [idx for idx, name in enumerate(header) if name in {"text", "ticket body"}]
    if len(text_columns) != 1:
        raise UploadError("Provide exactly one text or Ticket Body column.")
    text_index = text_columns[0]
    id_index = next((i for i, value in enumerate(header) if value in {"ticket_id", "ticket id"}), None)
    tickets = []
    for number, row in enumerate(rows, start=2):
        if number > MAX_BATCH_ROWS + 1:
            raise UploadError(f"Upload at most {MAX_BATCH_ROWS} ticket rows.", status=413)
        if len(row) > len(header):
            tickets.append(UploadedTicket(number, None, error="Row contains more fields than the header."))
            continue
        body = row[text_index] if text_index < len(row) else None
        identifier = row[id_index] if id_index is not None and id_index < len(row) else None
        ticket_id = str(identifier)[:_MAX_TICKET_ID] if identifier is not None and identifier != "" else None
        tickets.append(UploadedTicket(number, body, ticket_id))
    if not tickets:
        raise UploadError("Include at least one ticket row below the header.")
    return tickets


def _xlsx_tickets(content: bytes) -> list[UploadedTicket]:
    with ZipFile(io.BytesIO(content)) as archive:
        members = archive.infolist()
        if len(members) > 512 or sum(member.file_size for member in members) > _MAX_XLSX_EXPANDED:
            raise UploadError("The expanded XLSX file exceeds the workbook limit.", status=413)
    with closing(load_workbook(io.BytesIO(content), read_only=True, data_only=False, keep_links=False)) as workbook:
        sheet = workbook.worksheets[0]
        if sheet.max_column and sheet.max_column > _MAX_COLUMNS:
            raise UploadError("Provide a worksheet with at most 64 columns.")
        if sheet.max_row and sheet.max_row > MAX_BATCH_ROWS + 1:
            raise UploadError(f"Upload at most {MAX_BATCH_ROWS} ticket rows.", status=413)
        # Do not rely solely on worksheet dimension metadata.
        sheet.reset_dimensions()
        rows = (
            [None if cell.data_type in {"f", "e"} else cell.value for cell in row]
            for row in sheet.iter_rows(max_col=_MAX_COLUMNS + 1)
        )
        return _tickets(iter(_trim_xlsx_rows(rows)))


def _trim_xlsx_rows(rows):
    for row in rows:
        while row and row[-1] is None:
            row.pop()
        yield row


def read_upload(filename: str, content: bytes) -> list[UploadedTicket]:
    if len(content) > MAX_UPLOAD_BYTES:
        raise UploadError("Upload a file no larger than 2 MiB.", status=413)
    suffix = Path(filename).suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise UploadError("Upload a UTF-8 CSV or an XLSX workbook.", status=415)
    if not content:
        raise UploadError("The uploaded file is empty.")
    try:
        if suffix == ".csv":
            with io.StringIO(content.decode("utf-8-sig"), newline="") as stream:
                return _tickets(csv.reader(stream, strict=True))
        return _xlsx_tickets(content)
    except UploadError:
        raise
    except (BadZipFile, InvalidFileException, ParseError, DefusedXmlException, csv.Error,
            IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        raise UploadError("The uploaded file could not be read as CSV or XLSX.") from error
