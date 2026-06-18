Dropzone.autoDiscover = false;

function init() {
    let dz = new Dropzone("#dropzone", {
        url: "/",
        maxFiles: 1,
        addRemoveLinks: true,
        dictDefaultMessage: "",   // We supply our own message HTML
        autoProcessQueue: false
    });

    // FIX: Keep only the latest file — remove the previous one when a new one is added
    dz.on("addedfile", function () {
        if (dz.files[1] != null) {
            dz.removeFile(dz.files[0]);
        }
    });

    dz.on("complete", function (file) {
        // Restore button text once dropzone finishes
        $("#btnSpinner").hide();
        $("#btnText").show();       // re-show label (kept as text node so this is a no-op but safe)
        $("#submitBtn").prop("disabled", false);

        let imageData = file.dataURL;

        var url = "https://sports-classifier-api.onrender.com/classify_image";

        $.post(url, {
            image_data: imageData
        }, function (data, status) {
            console.log(data);

            // FIX: Also handle the error dict returned by our improved util.py
            if (!data || data.length === 0 || data[0].error) {
                $("#resultHolder").hide();
                $("#divClassTable").hide();
                $("#error").show();
                return;
            }

            // Reset all bars and scores before showing new results
            // so stale values from a previous classification never linger
            let players = [
                "lionel_messi",
                "maria_sharapova",
                "roger_federer",
                "serena_williams",
                "virat_kohli"
            ];
            players.forEach(function(p) {
                $("#score_" + p).html("—");
                $("#bar_"   + p).css("width", "0%");
            });

            // Find the detection with the highest confidence score
            let match = null;
            let bestScore = -1;
            for (let i = 0; i < data.length; ++i) {
                let maxScoreForThisClass = Math.max(...data[i].class_probability);
                if (maxScoreForThisClass > bestScore) {
                    match = data[i];
                    bestScore = maxScoreForThisClass;
                }
            }

            if (match) {
                $("#error").hide();
                $("#resultHolder").show();
                $("#divClassTable").show();

                // Populate the matched athlete card in results
                // FIX: Closing bracket was missing in the original jQuery selector
                $("#resultHolder").html($(`[data-player="${match.class}"]`).html());

                // Populate probability scores and animate bars.
                // FIX: Never use for...in to iterate class_dictionary — JS objects do NOT
                // guarantee key order, so scores get assigned to the wrong athlete's bar.
                // Instead, iterate the fixed ordered players array and look up each index
                // explicitly from class_dictionary, so mapping is always correct.
                let classDictionary = match.class_dictionary;
                players.forEach(function(personName) {
                    // classDictionary gives us the array index for this athlete
                    let index = classDictionary[personName];

                    // Guard: skip if this athlete isn't in the server's dictionary
                    if (index === undefined) return;

                    let probabilityScore = match.class_probability[index];

                    // Guard: skip if probability is missing or invalid
                    if (probabilityScore === undefined || probabilityScore === null) return;

                    let scoreEl = "#score_" + personName;
                    let barEl   = "#bar_"   + personName;

                    $(scoreEl).html(probabilityScore.toFixed(2) + "%");
                    // Clamp between 0–100 so a negative score never breaks the bar
                    $(barEl).css("width", Math.min(100, Math.max(0, probabilityScore)) + "%");
                });
            }
        }).fail(function () {
            // Handle network / server errors gracefully
            $("#resultHolder").hide();
            $("#divClassTable").hide();
            $("#error").show();
            console.error("Server request failed. Make sure the Flask server is running on port 5000.");
        });
    });

    // Trigger dropzone processing when Classify button is clicked
    $("#submitBtn").on("click", function (e) {
        if (dz.files.length === 0) {
            alert("Please upload an image first.");
            return;
        }
        // Show loading state on button
        $("#btnSpinner").show();
        $("#submitBtn").prop("disabled", true);
        dz.processQueue();
    });
}

$(document).ready(function () {
    console.log("Sports Classifier ready.");

    // Hide result panels on load
    $("#error").hide();
    $("#resultHolder").hide();
    $("#divClassTable").hide();

    init();
});