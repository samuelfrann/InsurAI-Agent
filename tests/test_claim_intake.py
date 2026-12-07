"""Tests for the claim-intake rules and the verdict/status line.

Run from the InsurAI-Agent folder:
    python -m unittest discover -s tests -t . -v
"""
import unittest
from datetime import date

from backend.services.claim_intake import (
    ClaimFormData, PolicyScheduleData, _date, check_red_flags, derive_fields,
)
from backend.services.verdict import NOT_SCORED_LINE, compute_verdict, main_factor, status_line


def values(fields: dict) -> dict:
    return {k: v["value"] for k, v in fields.items()}


class DateParsing(unittest.TestCase):
    def test_day_first(self):
        self.assertEqual(_date("14/11/2026"), date(2026, 11, 14))
        self.assertEqual(_date("03/04/2026"), date(2026, 4, 3))  # 3 April, not 4 March
        self.assertEqual(_date("2026-11-14"), date(2026, 11, 14))

    def test_month_first_is_not_silently_accepted(self):
        # "11/14/2026" (US style) has no 14th month: it must not become a wrong date
        self.assertIsNone(_date("11/14/2026"))


class DerivedFields(unittest.TestCase):
    form = ClaimFormData(date_of_loss="2026-11-14", vehicle_make="Toyota",
                         vehicle_year_of_manufacture="2015", police_station="(none)")
    reported = date(2026, 11, 28)

    def test_dates_are_calculated_not_assumed(self):
        v = values(derive_fields(self.form, None, self.reported))
        self.assertEqual(v["DayOfWeek"], "Saturday")         # 14 Nov 2026 is a Saturday
        self.assertEqual(v["Month"], "Nov")
        self.assertEqual(v["Year"], "2026")
        self.assertEqual(v["WeekOfMonth"], "2")               # days 8–14
        self.assertEqual(v["DayOfWeekClaimed"], "Saturday")   # 28 Nov 2026
        self.assertEqual(v["MonthClaimed"], "Nov")
        self.assertEqual(v["WeekOfMonthClaimed"], "4")
        self.assertEqual(v["AgeOfVehicle"], "11")

    def test_placeholder_police_station_means_no_report(self):
        v = values(derive_fields(self.form, None, self.reported))
        self.assertEqual(v["PoliceReportFiled"], "No")
        self.assertEqual(v["WitnessPresent"], "No")

    def test_policy_schedule_fills_policy_fields(self):
        policy = PolicyScheduleData(cover_type="Comprehensive", period_start="2026-11-02", sum_insured_ngn="9000000",
                                    intermediary="Leadway Brokers", vehicles_on_policy="3")
        v = values(derive_fields(self.form, policy, self.reported))
        self.assertEqual(v["Days_Policy_Accident"], "8 to 15")   # 12 days
        self.assertEqual(v["Days_Policy_Claim"], "15 to 30")     # 26 days
        self.assertEqual(v["BasePolicy"], "Comprehensive")
        self.assertEqual(v["VehicleValueNGN"], "9000000")
        self.assertEqual(v["AgentType"], "External")
        self.assertEqual(v["NumberOfCars"], "3 to 4")

    def test_direct_sale_is_internal(self):
        v = values(derive_fields(self.form, PolicyScheduleData(intermediary="direct"), self.reported))
        self.assertEqual(v["AgentType"], "Internal")


class RedFlags(unittest.TestCase):
    def test_photo_metadata_notes_are_merged(self):
        findings = [{"file_name": f"p{i}.jpg", "integrity": "unverified", "message": "No metadata"} for i in range(3)]
        titles = [f["title"] for f in check_red_flags(None, None, date(2026, 11, 28), findings)]
        self.assertEqual(titles, ["3 photos have no metadata"])

    def test_different_vehicle_is_high(self):
        ev = [{"file_name": "a.jpg", "matches_claimed_vehicle": "no", "vehicle_reason": "Shows a Matrix"},
              {"file_name": "b.jpg", "matches_claimed_vehicle": "no", "vehicle_reason": "Shows a Matrix"}]
        flags = check_red_flags(ClaimFormData(vehicle_make="Toyota"), None, date(2026, 11, 28), [], ev)
        high = [f["title"] for f in flags if f["level"] == "high"]
        self.assertEqual(high, ["Photo doesn't show the claimed vehicle (2 photos)"])


class StatusLine(unittest.TestCase):
    high = [{"level": "high", "title": "Photo doesn't show the claimed vehicle", "detail": "x.jpg: Shows a Matrix."}]

    def scored(self, **kw):
        base = {"scored": True, "probability_pct": 12.0, "risk_level": "LOW", "fault_confirmed": True,
                "fault_used": "Third Party", "auto_filled": [], "factors": []}
        return {**base, **kw}

    def test_1_not_scored(self):
        self.assertEqual(status_line({"scored": False}, self.high), NOT_SCORED_LINE)
        # the checks can still refer it
        self.assertEqual(compute_verdict({"scored": False}, self.high)["outcome"], "refer")

    def test_2_high_check_overrules(self):
        line = status_line(self.scored(), self.high)
        self.assertEqual(line, "12.0% · Low, but overruled: the photos show a different vehicle.")

    def test_3_fault_unconfirmed(self):
        line = status_line(self.scored(fault_confirmed=False, fault_used="Policy Holder"), [])
        self.assertIn("Scored as if the insured was at fault", line)

    def test_4_main_factor_in_plain_words(self):
        r = self.scored(factors=[
            {"feature": "Fault", "value": "Third Party", "direction": "lowers risk"},  # lowering factors are skipped
            {"feature": "Days_Policy_Accident", "value": "1 to 7", "direction": "increases risk"},
        ])
        self.assertEqual(status_line(r, []), "12.0% · Low. Main factor: the loss came 1 to 7 days after the policy started.")

    def test_main_factor_never_an_assumed_value_or_unconfirmed_fault(self):
        r = self.scored(fault_confirmed=False, auto_filled=[{"field": "AgentType"}], factors=[
            {"feature": "Fault", "value": "Policy Holder", "direction": "increases risk"},
            {"feature": "AgentType", "value": "External", "direction": "increases risk"},
            {"feature": "PoliceReportFiled", "value": "No", "direction": "increases risk"},
        ])
        self.assertEqual(main_factor(r), "no police report filed")


if __name__ == "__main__":
    unittest.main()
