name: Build Yemen & Regional Weather (.json.gz)


​on:


schedule:


# توقيت النشر الرسمي لـ ECMWF 0.1° (~9 كم) هو ~T+9h34m:


# 10:15 UTC = 01:15 ظهراً بتوقيت اليمن (يلتقط دورة 00Z كاملة)


- cron: '15 10 * * *'


# 22:15 UTC = 01:15 بعد منتصف الليل بتوقيت اليمن (يلتقط دورة 12Z كاملة)


- cron: '15 22 * * *'


workflow_dispatch:


inputs:


ecmwf_resol:


description: 'دقة الأوروبي ECMWF (0p1 ≈ 9 كم أو 0p25 أسرع)'


required: true


default: '0p1'


type: choice


options:


- '0p1'


- '0p25'


include_icon:


description: 'تضمين الألماني DWD ICON (~13 كم)'


required: false


default: true


type: boolean


skip_cfs:


description: 'تخطّي نموذج 45 يوماً (CFSv2) لتسريع البناء'


required: false


default: false


type: boolean


cfs_mode:


description: 'فاصل CFSv2 لـ 45 يوماً (daily خفيف أو 6h كل 6 ساعات)'


required: false


default: 'daily'


type: choice


options:


- 'daily'


- '6h'


​permissions:


contents: write


​concurrency:


group: build-weather-latest


cancel-in-progress: false


​jobs:


build-and-publish:


runs-on: ubuntu-24.04


timeout-minutes: 55


​steps:


- name: Checkout repository


uses: actions/checkout@v4


​- name: Set up Python 3.11


uses: actions/setup-python@v5


with:


python-version: '3.11'


​- name: Cache DWD ICON grid coordinates


uses: actions/cache@v4


with:


path: .icon_cache


key: dwd-icon-r03b07-coords-v1


​- name: Install system GRIB2 libraries (eccodes + libaec)


run: |


sudo apt-get update -qq


sudo apt-get install -y -qq libeccodes0 libeccodes-dev libaec0 libaec-dev


​- name: Install Python packages


run: |


python -m pip install --upgrade pip -q


pip install -q requests numpy scipy xarray cfgrib eccodes


​- name: Build .json.gz forecast bundles


env:


GITHUB_REPOSITORY: {{ github.repository }}


PYTHONUNBUFFERED: "1"


run: |


EC_RES="{{ inputs.ecmwf_resol || '0p1' }}"


CFS_MODE="{{ inputs.cfs_mode || 'daily' }}"


EXTRA=""


if [ "{{ inputs.skip_cfs }}" = "true" ]; then


EXTRA="EXTRA --skip-cfs"


fi


if [ "{{ inputs.include_icon }}" = "false" ]; then


EXTRA="$EXTRA --skip-icon"


fi


python yemen_cloud_builder.py 


--out-dir dist 


--ecmwf-resol "$EC_RES" 


--workers 8 


--days 15 


--cfs-mode "$CFS_MODE" 


--icon-cache-dir .icon_cache 


$EXTRA


​- name: Publish permanent latest Release assets


env:


GH_TOKEN: ${{ github.token }}


run: |


TAG="latest"


TITLE="أحدث حزم الطقس (ECMWF 9km • GFS 15d 3h • ICON 13km • Arabia 22km • CFSv2 45d)"


if gh release view "$TAG" >/dev/null 2>&1; then


gh release edit "$TAG" --title "$TITLE" --notes-file dist/RELEASE_NOTES.md


gh release upload "$TAG" dist/.json.gz dist/manifest.json --clobber


else


gh release create "$TAG" dist/.json.gz dist/manifest.json 


--title "$TITLE" 


--notes-file dist/RELEASE_NOTES.md 


--latest


fi


​- name: Publish CORS-free data to gh-pages branch


env:


GH_TOKEN: {{ github.token }}


run: |


rm -rf /tmp/gh_pages_deploy


mkdir -p /tmp/gh_pages_deploy/data


cp dist/*.json.gz dist/manifest.json /tmp/gh_pages_deploy/data/


if [ -f "ecmwf_9km_yemen_viewer.html" ]; then


cp ecmwf_9km_yemen_viewer.html /tmp/gh_pages_deploy/index.html


fi


cd /tmp/gh_pages_deploy


touch .nojekyll


git init -b gh-pages


git config user.name "github-actions[bot]"


git config user.email "41898282+github-actions[bot]@users.noreply.github.com"


git add -A


git commit -m "Update weather data $(date -u +'%Y-%m-%d %H:%MZ')"


git push --force "https://x-access-token:${GH_TOKEN}@github.com/{{ github.repository }}.git" gh-pages


​- name: Verify generated files


run: |


ls -lh dist/


cat dist/manifest.json


