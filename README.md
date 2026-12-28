# dj

Analyzes a folder of mp3s (BPM, key, genre), orders them into a DJ set with a rising tempo arc and
harmonic (Camelot) transitions, and publishes the tracklist with play/download links at
https://dj.walczaki.com.

## Analyze & sort (local)

```bash
python3 -m venv .venv && .venv/bin/pip install essentia-tensorflow mutagen numpy
mkdir -p models && cd models
curl -LO https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb
curl -LO https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.pb
curl -LO https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json
cd ..

# every list lives in lists/<id>/ ; --list N picks it (default: newest)
.venv/bin/python djmat.py --list 2 analyze           # lists/2/mp3/*.mp3 -> analysis.json / analysis.csv
.venv/bin/python djmat.py --list 2 sort              # print set order -> order.csv
.venv/bin/python djmat.py --list 2 rename --apply    # "01 - 120 BPM - 5A - Deep House - <original>.mp3"
.venv/bin/python djmat.py --list 2 undo              # restore original names
.venv/bin/python djmat.py --list 2 zip               # -> lists/2/mp3/dj-set.zip ("Download all" button)
.venv/bin/python djmat.py --list 2 mix [--tracks 1-4] # -> lists/2/mix/mix.mp3 + mix.cue + tracklist.txt (player)
.venv/bin/python djmat.py --list 2 web --name "Name" # -> public/data/2.json + lists.json index (commit them)
```

`mix` needs the Rubber Band CLI. Without root it can be unpacked locally into `tools/`
(`apt-get download rubberband-cli librubberband2 ...` + `dpkg -x`, wrapper `tools/rubberband`);
ffmpeg comes from the `imageio-ffmpeg` pip package. Extra pip deps: `scipy soundfile imageio-ffmpeg`.

## Deploy

Every push to `main` builds an nginx image with `public/`, pushes it to GHCR and applies `k8s.yaml`
on the k3s server (same workflow as `ip`). Secrets: `VPS_HOST`, `VPS_SSH_KEY`.

The page reads its database from `/data/`: `lists.json` (index, newest first in the selector) and
`<id>.json` per list. `?list=<id>` in the URL picks the list. The JSON files and `lists/<id>/` work files are
**not kept in git**: `djmat.py web` writes them to `public/data/`, then copy them to the server (no deploy needed):

```bash
scp public/data/*.json debian@$VPS_HOST:/srv/dj/data/
```

MP3s are not in the image or the repo. They are served from `/srv/dj/mp3/<id>/` on the server (hostPath):

```bash
ssh debian@$VPS_HOST 'sudo mkdir -p /srv/dj/mp3 && sudo chown debian /srv/dj/mp3'
.venv/bin/python djmat.py zip
ssh debian@$VPS_HOST 'mkdir -p /srv/dj/mp3/2'
scp lists/2/mp3/*.mp3 lists/2/mp3/dj-set.zip debian@$VPS_HOST:/srv/dj/mp3/2/
scp lists/2/mix/mix.mp3 debian@$VPS_HOST:/srv/dj/mp3/2/dj-mix.mp3
```

After the first run make the GHCR package public (Packages → dj → Package settings → Change visibility),
then re-run the workflow.

## Backups

Every night at 5:00 (Warsaw) the CronJob `dj-backup` copies `/srv/dj` (the mp3s, zips, mixes and `data/*.json`) to two
[restic](https://restic.net) repositories and checks them:

- `/mnt/backup/dj` on the server's second disk, for mistakes, bad updates and a failure of the system disk,
- `dj` in the bucket `walczaki-backup` in Cloudflare R2, encrypted, for when the whole server is lost.

Each keeps 14 daily, 8 weekly, 12 monthly and 10 yearly copies. Unchanged files take no extra space. The work files in
`lists/` on your computer are not in them.

The keys to R2 and the password of the copies there are in the secret `backup-r2`, made by hand as described in
[garden](https://github.com/mwalczak/garden#backups), here in the namespace `default`. **Without the password the copies
in R2 can't be read.** Without the secret, only the copy on the server is made.

The workflow **Backups** fails when the last good copy is over a day old, so GitHub sends an e-mail. Started by hand, it
makes a copy right away. GitHub pauses scheduled workflows after 60 days without commits (it e-mails first): the copies
go on, but nobody is told when they fail, so re-enable it under Actions.

The disk is mounted at `/mnt/backup` by its line in `/etc/fstab`, and shared with the other projects. When it isn't
mounted, copies fail instead of filling the system disk. A new server needs such a disk and the directory
`/mnt/backup/dj` (`sudo mkdir`) before its first copy.

To restore, on the server:

```sh
kubectl create job --from=cronjob/dj-backup dj-before-restore    # keep the present state too
kubectl wait --for=condition=complete job/dj-before-restore --timeout=1h
kubectl logs job/dj-before-restore                               # lists the copies: pick an ID

kubectl create job --from=cronjob/dj-restore dj-restore --dry-run=client -o yaml |
  sed 's/value: latest/value: 1a2b3c4d/' | kubectl apply -f -    # the ID; `latest` would be the copy just made
kubectl wait --for=condition=complete job/dj-restore --timeout=1h
kubectl delete job dj-before-restore dj-restore
```

To take the copy from R2, where the IDs differ, also add `-e 's/value: server/value: r2/'` to `sed` (and `-e` before the
other expression). The job `dj-before-restore` lists the copies of both. On a new server skip that job and take
`latest`, before the first nightly copy.

Files from the copy are put back, and files added since stay on the disk. The page works all the time.
