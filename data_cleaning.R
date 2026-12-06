# =============================================================================
# Matric Marks Project (STTN 327) - Data Cleaning
# -----------------------------------------------------------------------------
# Combines the rural / urban / suburban sheets of the raw matric workbook,
# removes duplicate learners, fixes out-of-range marks and category typos,
# converts income to numeric, and saves the cleaned dataset.
#
# Usage:   Rscript data_cleaning.R
# Input:   data/05 Project - matric_data.xlsx   (sheets: rural, urban, suburban)
# Output:  data/cleaned_data.xlsx
# =============================================================================

# ---- Packages ---------------------------------------------------------------
required_packages <- c("readxl", "writexl")
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
  library(pkg, character.only = TRUE)
}

# ---- Configuration ----------------------------------------------------------
RAW_FILE    <- file.path("data", "05 Project - matric_data.xlsx")
OUTPUT_FILE <- file.path("data", "cleaned_data.xlsx")
AREAS       <- c("rural", "urban", "suburban")   # sheet names = Area labels

# Known category typos -> standard labels (applied to mother_ed and father_ed)
EDUCATION_FIXES <- c(
  "No-school()"     = "No-school",
  "Basic education" = "Basic education(NQF levels 1 to 4)",
  "TVET"            = "TVET(NQF levels 2-6)"
)
EDUCATION_LEVELS <- c(
  "No-school",
  "Basic education(NQF levels 1 to 4)",
  "TVET(NQF levels 2-6)",
  "Higher education(NQF levels 1 to 5)"
)

# Manual corrections for impossible average marks (sign / decimal-point typos)
AVG_MARK_FIXES <- c(`-69.19` = 69.19, `155.5` = 15.55, `172.9` = 17.29)

# ---- 1. Combine the three area sheets into one data frame -------------------
read_area_sheet <- function(area) {
  sheet <- as.data.frame(read_excel(RAW_FILE, sheet = area))
  sheet$Area <- area
  sheet
}

matric <- do.call(rbind, lapply(AREAS, read_area_sheet))
cat("Rows after combining sheets:", nrow(matric), "\n")

# ---- 2. Income: strip non-numeric characters and convert to numeric ---------
# (Only needed when income was read as text because of stray symbols/spaces.)
if (!is.numeric(matric$income)) {
  not_numeric <- is.na(suppressWarnings(as.numeric(matric$income))) &
    !is.na(matric$income)
  cat("Income values that were not numeric:\n")
  print(matric$income[not_numeric])

  matric$income <- as.numeric(gsub("[^0-9.]", "", matric$income))
}
cat("Missing income values:", sum(is.na(matric$income)), "\n")

# ---- 3. Out-of-range values -------------------------------------------------
# Average mark must lie between 0 and 100
bad_marks <- which(matric$avg_mark < 0 | matric$avg_mark > 100)
cat("Rows with impossible avg_mark:", bad_marks, "\n")

for (wrong_value in names(AVG_MARK_FIXES)) {
  matric$avg_mark[matric$avg_mark == as.numeric(wrong_value)] <-
    AVG_MARK_FIXES[[wrong_value]]
}

# Attendance must lie between 0 and 100 (report only, no automatic fix)
bad_attendance <- which(matric$attend < 0 | matric$attend > 100)
cat("Rows with impossible attend:", bad_attendance, "\n")

# ---- 4. Category typos ------------------------------------------------------
cat("\nschool levels:\n");     print(table(matric$school))

fix_education <- function(x) {
  fixed <- ifelse(x %in% names(EDUCATION_FIXES), EDUCATION_FIXES[x], x)
  unname(fixed)
}
matric$mother_ed <- fix_education(matric$mother_ed)
matric$father_ed <- fix_education(matric$father_ed)

cat("\nmother_ed levels after cleaning:\n"); print(table(matric$mother_ed))
cat("\nfather_ed levels after cleaning:\n"); print(table(matric$father_ed))

unexpected <- setdiff(
  unique(c(matric$mother_ed, matric$father_ed)),
  c(EDUCATION_LEVELS, NA)
)
if (length(unexpected) > 0) {
  warning("Unexpected education levels remain: ",
          paste(unexpected, collapse = ", "))
}

# ---- 5. Remove duplicate learners -------------------------------------------
# The first column is the record identifier, so it is ignored when looking
# for duplicates. Duplicates are removed AFTER the fixes above so that records
# that only differed by a typo are recognised as duplicates.
duplicate_rows <- duplicated(matric[, -1])
cat("\nDuplicate rows removed:", sum(duplicate_rows), "\n")
matric <- matric[!duplicate_rows, ]

# ---- 6. Save ----------------------------------------------------------------
write_xlsx(matric, OUTPUT_FILE)
cat("Cleaned data (", nrow(matric), " rows) saved to ", OUTPUT_FILE, "\n", sep = "")
