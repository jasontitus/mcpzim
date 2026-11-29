# Repository operational notes

## Zimfo iOS TestFlight

Do not reconstruct or improvise the TestFlight workflow from chat history.
Before building or uploading, read `docs/SIGNED_APP_BUILDS.md` and use the
repository script:

```sh
ios/scripts/testflight-upload.sh
```

On the Mac Studio, that script automatically loads the working App Store
Connect API-key mapping from the private, uncommitted file
`~/.config/zimfo/testflight.env`. Keep bundle ID `com.tiltastech.zimfo` and
team `A6G8H8NGAM`. Never commit the private key or local authentication file.

If archiving succeeds but export or upload fails, do not compile again. Retry
the retained archive with `MCPZIM_EXISTING_ARCHIVE` as documented in the
runbook. Treat the upload as accepted only after the archive gate line
(`archive unsigned by design …`, or `signature gate: OK` for a signed archive),
Xcode's `Upload succeeded` and `EXPORT SUCCEEDED` messages, and the script's
`upload submitted` message are present. Exit code 3 means the upload was
accepted and only internal-group assignment failed: do not upload that build
again, re-run the printed assignment command. Exit code 4 means App Store
Connect rejected the build in processing: fix the cause and upload a new build.
