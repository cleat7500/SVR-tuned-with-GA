set -x

python src/data-preprocessing/unix-time-convert.py
python src/data-preprocessing/change-load-time-format.py
python src/data-preprocessing/load-holiday.py
python src/data-preprocessing/join-data.py
python src/data-preprocessing/interpolation.py --no-plot
python src/data-preprocessing/clear-dupplicate.py
